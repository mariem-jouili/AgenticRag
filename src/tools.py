import json

from langchain.tools import tool
from langchain_tavily import TavilySearch

from src.config import (
    TAVILY_API_KEY,
    WEB_TOP_K
)

from src.rag_service import RAGService
from src.text_to_sql import TextToSQL


class AgentTools:

    def __init__(self, rag_service=None):

        # Reuse the existing RAG service
        self.rag_service = (
            rag_service
            if rag_service is not None
            else RAGService()
        )

        # Validate Tavily configuration
        if not TAVILY_API_KEY:
            raise ValueError("TAVILY_API_KEY is missing.")

        # Initialize web search
        self.web_search = TavilySearch(
            max_results=WEB_TOP_K
        )

        # Initialize Text-to-SQL on first use
        self.text_to_sql = None

    # ==============================
    # Tool 1: Local document search
    # ==============================

    def search_documents(self, query):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Invalid search query.")

        docs = self.rag_service.retriever.invoke(
            query.strip()
        )

        docs = [
            doc for doc in docs
            if doc.page_content.strip()
        ]

        results = []

        for rank, doc in enumerate(docs, start=1):

            results.append({
                "rank": rank,
                "source_type": "document",
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
                "content": doc.page_content,
                "url": None
            })

        return results

    # ==============================
    # Tool 2: SQL retrieval
    # ==============================

    def search_sql(self, query):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Invalid SQL search query.")

        if self.text_to_sql is None:

            self.text_to_sql = TextToSQL()

        result = self.text_to_sql.run(
            query.strip()
        )

        sources = []

        if result["success"]:

            content = json.dumps(
                {
                    "sql_query": result["query"],
                    "columns": result["columns"],
                    "rows": result["rows"],
                    "row_count": result["row_count"],
                    "truncated": result["truncated"],
                    "note": result["data_notice"]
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

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Invalid search query.")

        response = self.web_search.invoke({
            "query": query.strip()
        })

        if not isinstance(response, dict):
            raise RuntimeError("Invalid Tavily response.")

        if "results" not in response:
            raise RuntimeError("Tavily results unavailable.")

        results = []

        for rank, item in enumerate(
            response["results"], start=1
        ):

            results.append({
                "rank": rank,
                "source_type": "web",
                "source": item.get("title"),
                "page": None,
                "content": item.get("content", ""),
                "url": item.get("url")
            })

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

            """Query the structured SQL database for
            datasets, machine learning models,
            simulated experiments and performance metrics.
            Supports filtering, joins and aggregations.
            Read-only access."""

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