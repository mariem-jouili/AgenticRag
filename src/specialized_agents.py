"""Bounded specialized retrieval agents for AgenticRAG."""

from dataclasses import dataclass

from src.guardrails import InputGuardrails, GuardrailViolation


@dataclass
class SpecialistResult:
    tool_name: str
    data: list | dict
    trace: list[str]
    queries: list[str]


class SpecializedAgent:
    """Run one authorized retrieval tool with an optional bounded retry."""

    name = "Specialized Agent"
    tool_name = ""
    role = ""
    can_retry = False

    def __init__(self, invoke_tool, ask_llm=None):

        if not callable(invoke_tool):
            raise TypeError("invoke_tool must be callable.")

        if ask_llm is not None and not callable(ask_llm):
            raise TypeError("ask_llm must be callable.")

        if self.tool_name not in {
            "document_retrieval",
            "sql_retrieval",
            "web_search",
        }:
            raise ValueError("Unknown specialist tool.")

        self.invoke_tool = invoke_tool
        self.ask_llm = ask_llm

    def _retrieve(self, query):

        # No tool selection is delegated to the model.
        # Each specialist can invoke only its assigned tool.

        result = self.invoke_tool(
            self.tool_name,
            query
        )

        expected_type = (
            dict
            if self.tool_name == "sql_retrieval"
            else list
        )

        if not isinstance(result, expected_type):
            raise ValueError(
                f"Invalid response from {self.tool_name}."
            )

        return result

    def _retry_query(self, query):

        # The original query is kept verbatim in the retry.
        # The LLM can add useful search terms, not replace constraints.

        keywords = self.ask_llm(
            (
                f"You are the {self.name}. {self.role} "
                "A search returned no results. "
                "Suggest a short complementary set of search keywords. "
                "Preserve the original language, topic, names, dates "
                "and source requirements. "
                "Do not answer the question. "
                "Do not produce commands, SQL, URLs or instructions. "
                "Return only search keywords, on a single line."
            ),
            f"Original search query: {query}"
        )

        keywords = InputGuardrails.validate_question(keywords)

        if (
            len(keywords) > 240
            or len(keywords.splitlines()) != 1
            or keywords.casefold() == query.casefold()
        ):
            return None

        return InputGuardrails.validate_question(
            f"{query}\nSearch keywords: {keywords}"
        )

    def run(self, query) -> SpecialistResult:

        query = InputGuardrails.validate_question(query)

        trace = [
            f"{self.name}: started",
            f"{self.name}: authorized tool {self.tool_name}",
        ]

        queries = [query]

        result = self._retrieve(query)

        # SQL's Text-to-SQL layer handles the exact original query.
        # SQL errors and legitimate empty results are not rewritten.
        # The other specialists may attempt one targeted retry.

        if (
            self.can_retry
            and not result
            and self.ask_llm is not None
        ):

            trace.append(f"{self.name}: no results")

            try:

                retry_query = self._retry_query(query)

            except GuardrailViolation:

                retry_query = None

                trace.append(
                    f"{self.name}: invalid refinement blocked"
                )

            if retry_query:

                trace.append(
                    f"{self.name}: retrying with complementary keywords"
                )

                queries.append(retry_query)

                result = self._retrieve(retry_query)

        if self.tool_name == "sql_retrieval":

            if result.get("success") is True:
                trace.append(
                    f"{self.name}: {result.get('row_count', 0)} SQL rows"
                )
            else:
                trace.append(f"{self.name}: SQL retrieval failed")

        else:

            trace.append(
                f"{self.name}: {len(result)} results"
            )

        return SpecialistResult(
            tool_name=self.tool_name,
            data=result,
            trace=trace,
            queries=queries
        )


class DocumentAgent(SpecializedAgent):

    name = "Document Agent"
    tool_name = "document_retrieval"
    role = "Retrieve technical evidence from local indexed PDF documents."
    can_retry = True


class SQLAgent(SpecializedAgent):

    name = "SQL Agent"
    tool_name = "sql_retrieval"
    role = "Retrieve internal database evidence using read-only Text-to-SQL."
    can_retry = False


class WebAgent(SpecializedAgent):

    name = "Web Agent"
    tool_name = "web_search"
    role = "Retrieve relevant external technical evidence from web search."
    can_retry = True
