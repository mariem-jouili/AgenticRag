from langchain_tavily import TavilySearch

from src.config import (
    TAVILY_API_KEY,
    WEB_TOP_K
)

from src.rag_service import RAGService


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

    # ==============================
    # Local document search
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
    # Web search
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