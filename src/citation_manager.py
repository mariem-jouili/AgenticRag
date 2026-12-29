import re

from src.agent_state import AgentState


class CitationManager:

    # ==============================
    # Extract citation identifiers
    # ==============================

    @staticmethod
    def extract_ids(answer):

        if not isinstance(answer, str):

            raise ValueError(
                "Invalid answer format."
            )

        citation_groups = re.findall(
            r"\[([^\[\]]+)\]",
            answer
        )

        cited_ids = set()

        for group in citation_groups:

            # Ignore non-citation brackets

            if not re.search(
                r"\bS\s*\d+\b",
                group,
                re.IGNORECASE
            ):

                continue

            # Validate citation format

            if not re.fullmatch(
                r"\s*S[1-9]\d*"
                r"(?:\s*,\s*S[1-9]\d*)*\s*",
                group,
                re.IGNORECASE
            ):

                raise ValueError(
                    "Invalid citation format."
                )

            cited_ids.update(
                int(number)

                for number in re.findall(
                    r"S(\d+)",
                    group,
                    re.IGNORECASE
                )
            )

        return sorted(cited_ids)

    # ==============================
    # Validate citations
    # ==============================

    @classmethod
    def validate_citations(
        cls,
        answer,
        source_count
    ):

        try:

            cited_ids = cls.extract_ids(answer)

        except ValueError:

            return False

        if not cited_ids:

            return False

        return all(
            1 <= index <= source_count
            for index in cited_ids
        )

    # ==============================
    # Resolve cited sources
    # ==============================

    @classmethod
    def resolve_sources(
        cls,
        answer,
        sources
    ):

        if not cls.validate_citations(
            answer,
            len(sources)
        ):

            raise ValueError(
                "Invalid citation identifiers."
            )

        cited_ids = cls.extract_ids(answer)

        return [
            {
                **sources[index - 1],
                "citation_id": f"S{index}"
            }

            for index in cited_ids
        ]

    # ==============================
    # Finalize verified citations
    # ==============================

    def finalize_citations(self, state: AgentState):

        trace = state.get("trace", []).copy()

        # Skip unsuccessful or unverified answers

        if (
            state.get("success") is not True
            or state.get("answer_verified") is not True
        ):

            return {
                "cited_sources": [],
                "citation_count": 0,

                "trace": trace + [
                    "Citation finalization skipped"
                ]
            }

        try:

            cited_sources = self.resolve_sources(
                state["answer"],
                state["sources"]
            )

            return {
                "cited_sources": cited_sources,

                "citation_count": len(cited_sources),

                "trace": trace + [
                    f"Citations finalized: "
                    f"{len(cited_sources)} cited sources"
                ]
            }

        except ValueError:

            return {
                "answer": "Unable to validate final citations.",
                "success": False,
                "answer_verified": False,
                "error": "Invalid final citations",

                "sources": [],
                "cited_sources": [],
                "citation_count": 0,

                "trace": trace + [
                    "Final citation validation failed"
                ]
            }