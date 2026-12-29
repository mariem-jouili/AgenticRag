"""MCP transport tests; --live requires the local HTTP MCP server."""

import argparse
from unittest.mock import Mock

from src.agent_nodes import AgentNodes
from src.agent_state import create_initial_state


DOCUMENT = {
    "rank": 1,
    "source_type": "document",
    "source": "test.pdf",
    "page": 1,
    "content": "Random Forest combines decision trees.",
    "url": None,
}


def make_nodes(mcp_client=None):
    # Avoid initializing real external services.
    nodes = AgentNodes.__new__(AgentNodes)
    nodes.registered_tools = {
        "document_retrieval": Mock(),
        "web_search": Mock(),
    }
    nodes.mcp_client = mcp_client
    return nodes


def make_state(*tools):
    state = create_initial_state("What is Random Forest?")
    state["selected_tools"] = list(tools)
    state["tool_requests"] = [
        {"tool_name": name, "query": "What is Random Forest?"}
        for name in tools
    ]
    return state


def test_direct():
    nodes = make_nodes()
    nodes.registered_tools["document_retrieval"].invoke.return_value = [DOCUMENT]
    result = nodes.execute_selected_tools(make_state("document_retrieval"))
    assert result["local_results"] == [DOCUMENT]
    nodes.registered_tools["document_retrieval"].invoke.assert_called_once_with(
        {"query": "What is Random Forest?"}
    )
    assert not any("MCP retrieval:" in step for step in result["trace"])
    print("TEST 1 PASSED: Direct execution preserved.")


def test_mcp():
    client = Mock()
    client.invoke.return_value = [DOCUMENT]
    nodes = make_nodes(client)
    result = nodes.execute_selected_tools(make_state("document_retrieval"))
    assert result["local_results"] == [DOCUMENT]
    assert "MCP retrieval: document_retrieval" in result["trace"]
    client.invoke.assert_called_once_with(
        "document_retrieval", "What is Random Forest?"
    )
    nodes.registered_tools["document_retrieval"].invoke.assert_not_called()
    print("TEST 2 PASSED: MCP tool executed instead of direct tool.")


def test_restrictions():
    client = Mock()
    nodes = make_nodes(client)
    result = nodes.execute_selected_tools(make_state("sql_retrieval"))
    assert result["tool_errors"]
    assert result["used_tools"] == []
    client.invoke.assert_not_called()
    print("TEST 3 PASSED: Disabled tool blocked before MCP.")


def test_partial_failure():
    client = Mock()
    client.invoke.side_effect = [
        [DOCUMENT],
        TimeoutError("Simulated MCP timeout"),
    ]
    nodes = make_nodes(client)
    result = nodes.execute_selected_tools(
        make_state("document_retrieval", "web_search")
    )
    assert result["local_results"] == [DOCUMENT]
    assert result["web_results"] == []
    assert "web_search: REQUEST_TIMEOUT" in result["tool_errors"]
    nodes.registered_tools["web_search"].invoke.assert_not_called()
    print("TEST 4 PASSED: MCP timeout handled; document result preserved.")


def test_live():
    from src.mcp_client import MCPToolClient

    nodes = make_nodes(MCPToolClient())
    result = nodes.execute_selected_tools(make_state("document_retrieval"))
    assert result["local_results"], result["tool_errors"]
    assert "MCP retrieval: document_retrieval" in result["trace"]
    nodes.registered_tools["document_retrieval"].invoke.assert_not_called()
    print("LIVE TEST PASSED:", len(result["local_results"]), "MCP documents.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()

    test_direct()
    test_mcp()
    test_restrictions()
    test_partial_failure()

    if args.live:
        test_live()

    print("All selected AgentNodes MCP tests passed!")


if __name__ == "__main__":
    main()
