import os
from pathlib import Path
from dotenv import load_dotenv

# ==============================
# Project paths
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
EVALUATION_DIR = DATA_DIR / "evaluation"
ASSETS_DIR = BASE_DIR / "assets"

# ==============================
# Environment variables
# ==============================

load_dotenv(BASE_DIR / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# ==============================
# Application configuration
# ==============================

APP_NAME = "AgenticRAG"
APP_VERSION = "2.0.0"
APP_DESCRIPTION = "Intelligent Agentic RAG Assistant"

# ==============================
# Chunking configuration
# ==============================

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# ==============================
# Embedding configuration
# ==============================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ==============================
# Vector database configuration
# ==============================

COLLECTION_NAME = "dataassist_knowledge"

# ==============================
# Retrieval configuration
# ==============================

TOP_K = 4

# ==============================
# Generation configuration
# ==============================

GEMINI_MODEL = "gemini-3.5-flash-lite"
TEMPERATURE = 0

# ==============================
# Agentic RAG configuration
# ==============================

WEB_TOP_K = 3
MAX_QUERY_REWRITES = 1
# ==============================
# SQL configuration
# ==============================

SQL_DB_PATH = BASE_DIR / "database" / "agentic_rag.db"

SQL_MAX_ROWS = 50
SQL_TIMEOUT_SECONDS = 3
SQL_MAX_QUERY_LENGTH = 4000

# ==============================
# Reflection configuration
# ==============================

MAX_ANSWER_REVISIONS = 1
# ==============================
# Conversational memory
# ==============================

MAX_MEMORY_TURNS = 5
MAX_MEMORY_TEXT_CHARS = 4000
# ==============================
# Guardrails configuration
# ==============================

MAX_QUESTION_LENGTH = 2000
# ==============================
# Agent execution limits
# ==============================

MAX_GRAPH_STEPS = 20
# ==============================
# API execution configuration
# ==============================

GEMINI_TIMEOUT_SECONDS = 30
GEMINI_MAX_RETRIES = 2

TAVILY_CONNECT_TIMEOUT = 5
TAVILY_READ_TIMEOUT = 20
TAVILY_MAX_ATTEMPTS = 2

API_RETRY_DELAY = 1