import json

from langchain.tools import tool

from src.config import WEB_TOP_K
from src.api_clients import search_tavily
from src.rag_service import RAGService
from src.text_to_sql import TextToSQL
from src.guardrails import InputGuardrails


class AgentTools:

    def __init__(self, rag_service=None):

        # Reuse the existing RAG service

        self.rag_service = (
            rag_service
            if rag_service is not None
            else RAGService()
        )

        # Initialize Text-to-SQL on first use

        self.text_to_sql = None

    # ==============================
    # Tool 1: Local document search
    # ==============================

    def search_documents(self, query):

        # Validate search query

        query = InputGuardrails.validate_question(
            query
        )

        docs = self.rag_service.retriever.invoke(
            query
        )

        results = []

        for doc in docs:

            content = doc.page_content

            if (
                not isinstance(content, str)
                or not content.strip()
            ):

                continue

            results.append({

                "rank": len(results) + 1,
                "source_type": "document",

                "source": doc.metadata.get(
                    "source"
                ),

                "page": doc.metadata.get(
                    "page"
                ),

                "content": content,
                "url": None
            })

        return results

    # ==============================
    # Tool 2: SQL retrieval
    # ==============================

    def search_sql(self, query):

        # Validate search query

        query = InputGuardrails.validate_question(
            query
        )

        # Initialize Text-to-SQL lazily

        if self.text_to_sql is None:

            self.text_to_sql = TextToSQL()

        # Execute Text-to-SQL

        result = self.text_to_sql.run(query)

        sources = []

        if result.get("success") is True:

            content = json.dumps(
                {
                    "sql_query": result["query"],
                    "columns": result["columns"],
                    "rows": result["rows"],
                    "row_count": result["row_count"],
                    "truncated": result["truncated"],

                    "note": result.get(
                        "data_notice",
                        ""
                    )
                },

                ensure_ascii=False
            )

            sources.append({

                "rank": 1,
                "source_type": "sql",
                "source": "agentic_rag.db",
                "page": None,
                "content": content,
                "url": None
            })

        return {
            **result,
            "sources": sources
        }

    # ==============================
    # Tool 3: Web search
    # ==============================

    def search_web(self, query):

        # Validate search query

        query = InputGuardrails.validate_question(
            query
        )

        # Centralized Tavily API client

        response = search_tavily(query)

        if not isinstance(response, dict):

            raise RuntimeError(
                "Invalid Tavily response."
            )

        raw_results = response.get("results")

        if not isinstance(raw_results, list):

            raise RuntimeError(
                "Tavily results unavailable."
            )

        results = []

        for item in raw_results:

            if not isinstance(item, dict):

                continue

            content = item.get("content", "")
            url = item.get("url")

            # Ignore empty content

            if (
                not isinstance(content, str)
                or not content.strip()
            ):

                continue

            # Accept HTTP and HTTPS source URLs only

            if (
                not isinstance(url, str)
                or not url.startswith(
                    ("https://", "http://")
                )
            ):

                continue

            results.append({

                "rank": len(results) + 1,

                "source_type": "web",

                "source": (
                    item.get("title") or url
                ),

                "page": None,
                "content": content,
                "url": url
            })

            # Limit returned results

            if len(results) >= WEB_TOP_K:

                break

        return results

    # ==============================
    # LangChain tools registration
    # ==============================

    def get_langchain_tools(self):

        @tool
        def document_retrieval(query: str) -> list[dict]:

            """Search local PDF documents for technical
            knowledge about Data Science, Machine Learning,
            Deep Learning, MLOps and Generative AI."""

            return self.search_documents(query)

        @tool
        def sql_retrieval(query: str) -> dict:

            """Query the structured SQL database using
            natural-language questions about datasets,
            machine learning models, simulated or measured
            experiments and performance metrics.

            Supports filtering, joins and aggregations.
            Read-only access. Do not provide raw SQL.
            """

            return self.search_sql(query)

        @tool
        def web_search(query: str) -> list[dict]:

            """Search the internet for external or
            up-to-date information and return web sources."""

            return self.search_web(query)

        return [
            document_retrieval,
            sql_retrieval,
            web_search
        ]