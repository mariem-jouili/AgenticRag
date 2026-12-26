from typing import TypedDict, Literal


# ==============================
# Source structure
# ==============================

class Source(TypedDict):

    rank: int
    source_type: Literal["document", "web"]
    source: str | None
    page: int | str | None
    content: str
    url: str | None


# ==============================
# Agent state
# ==============================

class AgentState(TypedDict, total=False):

    question: str
    query: str

    local_results: list[Source]
    web_results: list[Source]
    sources: list[Source]

    context_sufficient: bool | None
    rewrite_count: int

    answer: str
    success: bool
    error: str | None

    trace: list[str]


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

        "local_results": [],
        "web_results": [],
        "sources": [],

        "context_sufficient": None,
        "rewrite_count": 0,

        "answer": "",
        "success": False,
        "error": None,

        "trace": []
    }