from typing import TypedDict, Literal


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
    source_type: Literal["document", "sql", "web"]
    source: str | None
    page: int | str | None
    content: str
    url: str | None


# ==============================
# Agent state
# ==============================

class AgentState(TypedDict, total=False):

    # User question
    question: str
    query: str

    # Dynamic tool selection
    selected_tools: list[ToolName]
    used_tools: list[ToolName]
    tool_requests: list[ToolRequest]

    # Retrieved information
    local_results: list[Source]
    sql_results: list[Source]
    web_results: list[Source]
    sources: list[Source]

    # SQL execution information
    sql_queries: list[str]
    sql_row_count: int

    # Context evaluation
    context_sufficient: bool | None
    rewrite_count: int

    # Final answer
    answer: str
    success: bool

    # Error handling
    error: str | None
    tool_errors: list[str]

    # Execution trace
    trace: list[str]

    # Reflection
    reflection_count: int
    reflection_feedback: str
    answer_verified: bool | None


# ==============================
# Initial state
# ==============================

def create_initial_state(question: str) -> AgentState:

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please enter a valid question.")

    question = question.strip()

    return {
        "question": question,
        "query": question,

        "selected_tools": [],
        "used_tools": [],
        "tool_requests": [],

        "local_results": [],
        "sql_results": [],
        "web_results": [],
        "sources": [],

        "sql_queries": [],
        "sql_row_count": 0,

        "context_sufficient": None,
        "rewrite_count": 0,

        "answer": "",
        "success": False,

        "error": None,
        "tool_errors": [],

        "trace": [],
        "reflection_count": 0,
        "reflection_feedback": "",
        "answer_verified": None,
    }