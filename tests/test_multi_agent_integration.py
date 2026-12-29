"""Test optional supervisor execution in the real AgentNodes methods."""

import argparse
from unittest.mock import Mock

from src.agent_nodes import AgentNodes
from src.agent_state import create_initial_state
from src.supervisor_agent import SupervisorAgent


DOC = {
    "rank": 1,
    "source_type": "document",
    "source": "test.pdf",
    "page": 1,
    "content": "Random Forest combines decision trees.",
    "url": None,
}

SQL = {
    "success": True,
    "query": "SELECT COUNT(*) FROM experiments",
    "row_count": 1,
    "rows": [[16]],
    "sources": [{
        "rank": 1,
        "source_type": "sql",
        "source": "agentic_rag.db",
        "page": None,
        "content": '{"rows":[[16]]}',
        "url": None,
    }],
}

WEB = {
    "rank": 1,
    "source_type": "web",
    "source": "Example technical article",
    "page": None,
    "content": "Random Forest is an ensemble learning method.",
    "url": "https://example.com/forest",
}

QUESTION = "What is Random Forest?"
ALL_TOOLS = [
    "document_retrieval",
    "sql_retrieval",
    "web_search"
]


def build_nodes(tools, mcp_client=None, multi_agent=True):
    nodes = AgentNodes.__new__(AgentNodes)
    nodes.registered_tools = {name: Mock() for name in tools}
    nodes.mcp_client = mcp_client
    nodes.planner = Mock()
    nodes.ask_llm = Mock()
    nodes.supervisor = None

    if multi_agent:
        nodes.supervisor = SupervisorAgent(
            planner=nodes.planner,
            invoke_tool=nodes.invoke_retrieval_tool,
            allowed_tools=set(tools),
            ask_llm=nodes.ask_llm,
        )

    return nodes


def plan_and_execute(nodes, tools):
    state = create_initial_state(QUESTION)
    state["scope_status"] = "allowed"

    nodes.planner.plan.return_value = {
        "selected_tools": list(tools),
        "tool_requests": [
            {"tool_name": name, "query": QUESTION}
            for name in tools
        ],
        "trace": ["Selected tools"],
    }

    plan = nodes.plan_tools(state)
    result = nodes.execute_selected_tools({**state, **plan})

    return plan, result


def test_single_agent_mode():
    nodes = build_nodes(["document_retrieval"], multi_agent=False)
    nodes.registered_tools["document_retrieval"].invoke.return_value = [DOC]
    _, result = plan_and_execute(nodes, ["document_retrieval"])

    assert result["local_results"] == [DOC]
    nodes.planner.plan.assert_called_once()
    nodes.registered_tools["document_retrieval"].invoke.assert_called_once()
    assert not any("Supervisor:" in step for step in result["trace"])
    print("TEST 1 PASSED: Original single-agent mode preserved.")


def test_multi_agent_direct():
    nodes = build_nodes(ALL_TOOLS)
    nodes.registered_tools["document_retrieval"].invoke.return_value = [DOC]
    nodes.registered_tools["sql_retrieval"].invoke.return_value = SQL
    nodes.registered_tools["web_search"].invoke.return_value = [WEB]

    plan, result = plan_and_execute(nodes, ALL_TOOLS)

    assert plan["selected_tools"] == ALL_TOOLS
    assert result["local_results"] == [DOC]
    assert result["sql_row_count"] == 1
    assert result["sql_results"] == SQL["sources"]
    assert result["web_results"] == [WEB]
    assert any("Document Agent: started" in t for t in result["trace"])
    assert any("SQL Agent: started" in t for t in result["trace"])
    assert any("Web Agent: started" in t for t in result["trace"])
    nodes.planner.plan.assert_called_once()
    nodes.ask_llm.assert_not_called()
    print("TEST 2 PASSED: Three specialists delegated and merged correctly.")


def test_multi_agent_mcp():
    client = Mock()
    client.invoke.return_value = [DOC]
    nodes = build_nodes(["document_retrieval"], mcp_client=client)

    _, result = plan_and_execute(nodes, ["document_retrieval"])

    assert result["local_results"] == [DOC]
    assert "MCP retrieval: document_retrieval" in result["trace"]
    assert "Supervisor: delegating document_retrieval" in result["trace"]
    assert "Document Agent: started" in result["trace"]

    client.invoke.assert_called_once_with("document_retrieval", QUESTION)
    nodes.registered_tools["document_retrieval"].invoke.assert_not_called()
    print("TEST 3 PASSED: Multi-agent with MCP execution.")


def test_restrictions():
    client = Mock()
    client.invoke.return_value = [DOC]
    nodes = build_nodes(["document_retrieval"], mcp_client=client)

    plan, result = plan_and_execute(
        nodes, ["document_retrieval", "sql_retrieval"]
    )

    assert plan["selected_tools"] == ["document_retrieval"]
    assert result["used_tools"] == ["document_retrieval"]
    client.invoke.assert_called_once_with("document_retrieval", QUESTION)
    print("TEST 4 PASSED: Disabled agent blocked.")


def test_partial_failure():
    client = Mock()
    client.invoke.side_effect = [
        [DOC],
        TimeoutError("Simulated timeout"),
    ]
    nodes = build_nodes(["document_retrieval", "web_search"], mcp_client=client)
    _, result = plan_and_execute(
        nodes, ["document_retrieval", "web_search"]
    )

    assert result["local_results"] == [DOC]
    assert result["web_results"] == []
    assert "web_search: REQUEST_TIMEOUT" in result["tool_errors"]
    print("TEST 5 PASSED: Partial MCP failure preserved.")


def test_live():
    from src.mcp_client import MCPToolClient
    nodes = build_nodes(
        ["document_retrieval"],
        mcp_client=MCPToolClient()
    )
    _, result = plan_and_execute(nodes, ["document_retrieval"])

    assert result["local_results"], result["tool_errors"]
    assert "Document Agent: started" in result["trace"]
    assert "MCP retrieval: document_retrieval" in result["trace"]
    print("LIVE TEST PASSED:", len(result["local_results"]), "MCP documents.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    test_single_agent_mode()
    test_multi_agent_direct()
    test_multi_agent_mcp()
    test_restrictions()
    test_partial_failure()

    if args.live:
        test_live()

    print("All multi-agent integration tests passed!")


if __name__ == "__main__":
    main()
