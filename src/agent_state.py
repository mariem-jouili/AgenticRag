from typing import TypedDict, Literal

from src.conversation_memory import ConversationTurn
from src.guardrails import InputGuardrails


# ==============================
# Available tools
# ==============================

ToolName = Literal[
    "document_retrieval",
    "sql_retrieval",
    "web_search"
]


# ==============================
# Tool request structure
# ==============================

class ToolRequest(TypedDict):

    tool_name: ToolName
    query: str


# ==============================
# Source structure
# ==============================

class Source(TypedDict):

    rank: int

    source_type: Literal[
        "document",
        "sql",
        "web"
    ]

    source: str | None
    page: int | str | None
    content: str
    url: str | None


# ==============================
# Cited source structure
# ==============================

class CitedSource(Source):

    citation_id: str


# ==============================
# Agent state
# ==============================

class AgentState(TypedDict, total=False):

    # User question

    question: str
    query: str

    # Conversational memory

    thread_id: str | None
    original_question: str
    resolved_question: str
    conversation_history: list[ConversationTurn]
    memory_used: bool

    # Dynamic tool selection

    selected_tools: list[ToolName]
    used_tools: list[ToolName]
    tool_requests: list[ToolRequest]

    # Retrieved information

    local_results: list[Source]
    sql_results: list[Source]
    web_results: list[Source]
    sources: list[Source]

    # Citation tracking

    cited_sources: list[CitedSource]
    citation_count: int

    # SQL execution

    sql_queries: list[str]
    sql_row_count: int

    # Context evaluation

    context_sufficient: bool | None
    rewrite_count: int

    # Reflection

    reflection_count: int
    reflection_feedback: str
    answer_verified: bool | None

    # Source security

    blocked_sources: int

    # Scope guardrails

    scope_status: Literal[
        "allowed",
        "out_of_scope",
        "forbidden",
        "classification_error"
    ] | None

    # Final answer

    answer: str
    success: bool

    # Error handling

    error: str | None
    tool_errors: list[str]

    # Execution trace

    trace: list[str]


# ==============================
# Initial state
# ==============================

def create_initial_state(question: str) -> AgentState:

    # Validate user input

    question = InputGuardrails.validate_question(
        question
    )

    return {

        # User question

        "question": question,
        "query": question,

        # Conversational memory

        "thread_id": None,
        "original_question": question,
        "resolved_question": question,
        "conversation_history": [],
        "memory_used": False,

        # Dynamic tool selection

        "selected_tools": [],
        "used_tools": [],
        "tool_requests": [],

        # Retrieved information

        "local_results": [],
        "sql_results": [],
        "web_results": [],
        "sources": [],

        # Citation tracking

        "cited_sources": [],
        "citation_count": 0,

        # SQL execution

        "sql_queries": [],
        "sql_row_count": 0,

        # Context evaluation

        "context_sufficient": None,
        "rewrite_count": 0,

        # Reflection

        "reflection_count": 0,
        "reflection_feedback": "",
        "answer_verified": None,

        # Source security

        "blocked_sources": 0,

        # Scope guardrails

        "scope_status": None,

        # Final answer

        "answer": "",
        "success": False,

        # Error handling

        "error": None,
        "tool_errors": [],

        # Execution trace

        "trace": []
    }