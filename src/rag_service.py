import logging

from functools import lru_cache

import chromadb

from transformers.utils import logging as transformers_logging

from google.genai.errors import APIError

from langchain_chroma import Chroma

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_DIR,
    COLLECTION_NAME,
    TOP_K,
    GEMINI_MODEL
)

from src.api_clients import (
    create_gemini_model,
    is_rate_limit_error
)


logger = logging.getLogger(__name__)


# ==============================
# Load and cache embedding model
# ==============================

@lru_cache(maxsize=1)
def _load_embeddings():

    progress_enabled = (
        transformers_logging.is_progress_bar_enabled()
    )

    model_logger = logging.getLogger(
        "transformers.modeling_utils"
    )

    def keep_message(record):

        return (
            record.levelno != logging.WARNING
            or " LOAD REPORT" not in record.getMessage()
        )

    model_logger.addFilter(keep_message)

    transformers_logging.disable_progress_bar()

    try:

        return HuggingFaceEmbeddings(

            model_name=EMBEDDING_MODEL,

            model_kwargs={
                "device": "cpu"
            },

            encode_kwargs={
                "normalize_embeddings": True
            },

            show_progress=False
        )

    finally:

        model_logger.removeFilter(keep_message)

        if progress_enabled:

            transformers_logging.enable_progress_bar()


# ==============================
# Classical RAG service
# ==============================

class RAGService:

    def __init__(self):

        # ==============================
        # Validate configuration
        # ==============================

        if not GOOGLE_API_KEY:

            raise ValueError(
                "GOOGLE_API_KEY is missing."
            )

        if not CHROMA_DIR.exists():

            raise FileNotFoundError(
                "ChromaDB directory not found."
            )

        # ==============================
        # Initialize embeddings
        # ==============================

        self.embedding_model = _load_embeddings()

        # ==============================
        # Connect to ChromaDB
        # ==============================

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        self.collection = self.client.get_collection(
            name=COLLECTION_NAME
        )

        if self.collection.count() == 0:

            raise ValueError(
                "The vector database is empty."
            )

        # ==============================
        # Initialize vector store
        # ==============================

        self.vector_store = Chroma(

            client=self.client,

            collection_name=COLLECTION_NAME,

            embedding_function=self.embedding_model
        )

        # ==============================
        # Initialize retriever
        # ==============================

        self.retriever = self.vector_store.as_retriever(

            search_type="similarity",

            search_kwargs={
                "k": TOP_K
            }
        )

        # ==============================
        # Initialize instrumented Gemini
        # ==============================

        self.llm = create_gemini_model()

        # ==============================
        # Initialize generation prompt
        # ==============================

        self.prompt = self.create_prompt()

        # ==============================
        # Initialize generation chain
        # ==============================

        self.generation_chain = (

            self.prompt

            | self.llm

            | StrOutputParser()
        )

    # ==============================
    # Classical RAG prompt
    # ==============================

    def create_prompt(self):

        return ChatPromptTemplate.from_messages([
            (
                "system",
                """You are DataAssist AI, a technical assistant specialized
    in Data Science, Machine Learning, Deep Learning,
    MLOps and Generative AI.

    Follow these instructions:
    - Answer using only the provided context.
    - Ignore irrelevant information.
    - Do not invent information.
    - If the context is insufficient, say so.
    - Cite the source and page for your answer.
    - Answer in the same language as the question.
    """
            ),
            (
                "human",
                """Context:
    {context}

    Question:
    {question}
    """
            )
        ])

    # ==============================
    # Format retrieved documents
    # ==============================

    def format_docs(self, docs):

        return "\n\n".join(

            f"Source: "
            f"{doc.metadata.get('source', 'Unknown')}\n"

            f"Page: "
            f"{doc.metadata.get('page', 'Unknown')}\n"

            f"Content: {doc.page_content}"

            for doc in docs
        )

    # ==============================
    # Extract retrieved sources
    # ==============================

    def extract_sources(self, docs):

        sources = []

        for rank, doc in enumerate(
            docs,
            start=1
        ):

            sources.append({

                "rank": rank,

                "source": doc.metadata.get("source"),

                "page": doc.metadata.get("page"),

                "content": doc.page_content
            })

        return sources

    # ==============================
    # Create structured response
    # ==============================

    def create_response(
        self,
        answer,
        sources=None,
        success=True,
        error=None
    ):

        return {

            "success": success,

            "answer": answer,

            "sources": (
                sources
                if sources is not None
                else []
            ),

            "error": error
        }

    # ==============================
    # Classify execution errors
    # ==============================

    def classify_error(self, exception):

        # Detect API rate limits

        if is_rate_limit_error(exception):

            return (
                "API_RATE_LIMIT",
                "API quota or rate limit reached."
            )

        error = exception

        seen = set()

        while (
            error is not None
            and id(error) not in seen
        ):

            seen.add(id(error))

            # Timeout

            if isinstance(error, TimeoutError):

                return (
                    "REQUEST_TIMEOUT",
                    "The request took too long."
                )

            # Connection failure

            if isinstance(error, ConnectionError):

                return (
                    "CONNECTION_ERROR",
                    "Unable to connect to the service."
                )

            # Gemini API errors

            if isinstance(error, APIError):

                if error.code == 400:

                    return (
                        "INVALID_API_REQUEST",
                        "Invalid API request."
                    )

                if error.code in (401, 403):

                    return (
                        "API_AUTH_ERROR",
                        "API authentication or access error."
                    )

                if error.code == 404:

                    return (
                        "MODEL_UNAVAILABLE",
                        "The Gemini model is unavailable."
                    )

                if error.code == 429:

                    return (
                        "API_RATE_LIMIT",
                        "API quota or rate limit reached."
                    )

                if error.code in (
                    500,
                    502,
                    503,
                    504
                ):

                    return (
                        "API_UNAVAILABLE",
                        "Gemini service is temporarily unavailable."
                    )

            error = (
                error.__cause__
                or error.__context__
            )

        logger.error(
            "RAG error: %s",
            type(exception).__name__
        )

        return (
            "RAG_EXECUTION_ERROR",
            "An error occurred. Please try again later."
        )

    # ==============================
    # Backward-compatible error helper
    # ==============================

    def handle_error(self, exception):

        _, message = self.classify_error(
            exception
        )

        return message

    # ==============================
    # Execute classical RAG
    # ==============================

    def safe_rag_answer(self, question):

        # ==============================
        # 1. Validate question
        # ==============================

        if not isinstance(question, str):

            return self.create_response(

                answer="Please enter a valid question.",

                success=False,

                error="INVALID_TYPE"
            )

        if not question.strip():

            return self.create_response(

                answer="Please enter a valid question.",

                success=False,

                error="EMPTY_QUESTION"
            )

        question = question.strip()

        try:

            # ==============================
            # 2. Document retrieval
            # ==============================

            docs = self.retriever.invoke(
                question
            )

            if not docs:

                return self.create_response(

                    answer="No documents were found.",

                    success=False,

                    error="NO_DOCUMENTS"
                )

            # ==============================
            # 3. Context validation
            # ==============================

            docs = [
                doc
                for doc in docs
                if doc.page_content.strip()
            ]

            if not docs:

                return self.create_response(

                    answer="The retrieved context is empty.",

                    success=False,

                    error="EMPTY_CONTEXT"
                )

            # ==============================
            # 4. Build context
            # ==============================

            context = self.format_docs(
                docs
            )

            # ==============================
            # 5. Generate answer
            # ==============================

            answer = self.generation_chain.invoke({

                "context": context,

                "question": question
            })

            # ==============================
            # 6. Validate generated answer
            # ==============================

            if not answer.strip():

                return self.create_response(

                    answer="No answer could be generated.",

                    success=False,

                    error="EMPTY_ANSWER"
                )

            # ==============================
            # 7. Extract retrieved sources
            # ==============================

            sources = self.extract_sources(
                docs
            )

            # ==============================
            # 8. Return result
            # ==============================

            return self.create_response(

                answer=answer,

                sources=sources,

                success=True,

                error=None
            )

        # ==============================
        # Controlled error handling
        # ==============================

        except Exception as exception:

            code, message = self.classify_error(
                exception
            )

            return self.create_response(

                answer=message,

                success=False,

                error=code
            )

    # ==============================
    # Knowledge base statistics
    # ==============================

    def get_statistics(self):

        metadata = self.collection.get(
            include=["metadatas"]
        )["metadatas"]

        sources = {
            item["source"]

            for item in metadata

            if item and "source" in item
        }

        return {

            "documents": len(sources),

            "chunks": self.collection.count(),

            "top_k": TOP_K,

            "embedding_model": EMBEDDING_MODEL,

            "generation_model": GEMINI_MODEL
        }