import json

from src.agent_state import AgentState

from src.guardrails import PromptInjectionGuard


class SourceGuardrails:

    # ==============================
    # Inspect text
    # ==============================

    @staticmethod
    def contains_injection(text):

        if not isinstance(text, str):
            return False

        if PromptInjectionGuard.detect(text):
            return True

        # Examine individual lines

        for line in text.splitlines():

            line = line.strip().lstrip("-*#> ")

            if PromptInjectionGuard.detect(line):
                return True

        return False

    # ==============================
    # Inspect source
    # ==============================

    @classmethod
    def is_safe_source(cls, source, expected_type):

        if not isinstance(source, dict):
            return False

        if source.get("source_type") != expected_type:
            return False

        content = source.get("content")

        if not isinstance(content, str) or not content.strip():
            return False

        # Inspect source name and content

        for text in [
            source.get("source"),
            content
        ]:

            if cls.contains_injection(text):
                return False

        # Inspect structured SQL values

        if expected_type == "sql":

            try:

                payload = json.loads(content)

                if not isinstance(payload, dict):
                    return False

                rows = payload.get("rows")

                if not isinstance(rows, list):
                    return False

                for row in rows:

                    if not isinstance(row, list):
                        return False

                    for value in row:

                        if cls.contains_injection(value):
                            return False

                if cls.contains_injection(
                    payload.get("note")
                ):
                    return False

            except (ValueError, TypeError):

                return False

        return True

    # ==============================
    # Filter retrieved sources
    # ==============================

    def screen_sources(self, state: AgentState):

        trace = state.get("trace", []).copy()

        blocked_count = 0
        accepted_count = 0

        updates = {}

        source_mapping = {
            "local_results": "document",
            "sql_results": "sql",
            "web_results": "web"
        }

        for field, source_type in source_mapping.items():

            sources = state.get(field, [])

            accepted_sources = []

            for source in sources:

                if self.is_safe_source(
                    source,
                    source_type
                ):

                    accepted_sources.append(source)

                    accepted_count += 1

                else:

                    blocked_count += 1

                    trace.append(
                        f"Source blocked: {source_type}"
                    )

            updates[field] = accepted_sources

        previous_blocked = state.get(
            "blocked_sources",
            0
        )

        return {
            **updates,

            "sources": [],
            "context_sufficient": None,

            "blocked_sources": (
                previous_blocked + blocked_count
            ),

            "trace": trace + [
                f"Source screening: "
                f"{accepted_count} accepted, "
                f"{blocked_count} blocked"
            ]
        }