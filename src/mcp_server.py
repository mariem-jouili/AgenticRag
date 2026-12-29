import sys

from contextlib import redirect_stdout
from functools import lru_cache
from threading import RLock

from mcp.server.fastmcp import FastMCP


mcp = FastMCP(
    "AgenticRAG",
    host="127.0.0.1",
    port=8765,
    json_response=True
)

_tool_lock = RLock()


# ==============================
# Initialize existing tools
# ==============================

@lru_cache(maxsize=1)
def _load_tools():

    from src.tools import AgentTools

    return {
        tool.name: tool
        for tool in AgentTools().get_langchain_tools()
    }


# ==============================
# Execute tool safely
# ==============================

def _invoke_tool(name: str, query: str):

    with _tool_lock, redirect_stdout(sys.stderr):

        from src.guardrails import InputGuardrails

        query = InputGuardrails.validate_question(query)

        try:

            tool = _load_tools()[name]

            return tool.invoke({
                "query": query
            })

        except Exception as exc:

            raise RuntimeError(
                f"{name} failed: {type(exc).__name__}"
            ) from None


# ==============================
# MCP Tool 1: Document retrieval
# ==============================

@mcp.tool()
def document_retrieval(query: str) -> dict:

    """Search indexed technical PDF documents."""

    return {
        "results": _invoke_tool(
            "document_retrieval",
            query
        )
    }


# ==============================
# MCP Tool 2: SQL retrieval
# ==============================

@mcp.tool()
def sql_retrieval(query: str) -> dict:

    """Query the internal experiment database using
    natural-language questions. Read-only access.
    """

    return _invoke_tool(
        "sql_retrieval",
        query
    )


# ==============================
# MCP Tool 3: Web search
# ==============================

@mcp.tool()
def web_search(query: str) -> dict:

    """Search the web for external and up-to-date
    technical information.
    """

    return {
        "results": _invoke_tool(
            "web_search",
            query
        )
    }


# ==============================
# Start MCP server
# ==============================

if __name__ == "__main__":

    if "--http" in sys.argv:

        mcp.run(transport="streamable-http")

    else:

        mcp.run(transport="stdio")