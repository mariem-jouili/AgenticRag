import requests

from unittest.mock import Mock, patch

from langgraph.errors import GraphRecursionError

import src.api_clients as api_clients

from src.agent_graph import AgentGraph
from src.agent_nodes import AgentNodes
from src.agent_state import create_initial_state
from src.conversation_memory import ConversationMemory


# ==============================
# Simulated rate limit exception
# ==============================

class GoogleRateLimitError(Exception):

    pass


# ==============================
# Test graph error handling
# ==============================

def test_graph_errors():

    print("\n=== GRAPH ERROR HANDLING ===")

    # Avoid initializing real external services

    agent = AgentGraph.__new__(AgentGraph)

    agent.graph = Mock()

    agent.memory = ConversationMemory()

    test_cases = [
        (
            TimeoutError("Simulated timeout"),
            "REQUEST_TIMEOUT"
        ),
        (
            ConnectionError("Simulated connection failure"),
            "CONNECTION_ERROR"
        ),
        (
            GoogleRateLimitError("Simulated rate limit"),
            "API_RATE_LIMIT"
        ),
        (
            GraphRecursionError("Simulated recursion limit"),
            "GRAPH_RECURSION_LIMIT"
        ),
        (
            RuntimeError("Simulated unexpected error"),
            "AGENT_EXECUTION_ERROR"
        )
    ]

    for error, expected_code in test_cases:

        # Simulate errors using graph.stream()

        agent.graph.stream.reset_mock()

        agent.graph.stream.side_effect = error

        result = agent.run(
            "What is Random Forest?",
            thread_id="test_conversation"
        )

        print("\nExpected:", expected_code)
        print("Actual:", result["error"])
        print("Success:", result["success"])

        # Verify graph execution

        agent.graph.stream.assert_called_once()

        # Verify controlled failure

        assert result["success"] is False

        assert result["error"] == expected_code

        assert result["answer_verified"] is None

        # Verify that sources are discarded

        assert result["local_results"] == []

        assert result["sql_results"] == []

        assert result["web_results"] == []

        assert result["sources"] == []

        # Verify that citations are discarded

        assert result["cited_sources"] == []

        assert result["citation_count"] == 0

        # Verify execution trace

        assert (
            f"Execution stopped: {expected_code}"
            in result["trace"]
        )

        # Verify that failed answers are not stored

        assert agent.get_history(
            "test_conversation"
        ) == []

        print("TEST PASSED!")


# ==============================
# Test Tavily retry
# ==============================

def test_tavily_retry():

    print("\n=== TAVILY RETRY TEST ===")

    temporary_failure = Mock(
        status_code=503
    )

    successful_response = Mock(
        status_code=200
    )

    successful_response.json.return_value = {
        "results": [
            {
                "title": "Random Forest",
                "url": "https://example.com/random-forest",
                "content": (
                    "Random Forest combines decision trees."
                )
            }
        ]
    }

    with (
        patch.object(
            api_clients,
            "TAVILY_API_KEY",
            "test-key"
        ),

        patch.object(
            api_clients,
            "TAVILY_MAX_ATTEMPTS",
            2
        ),

        patch.object(
            api_clients.requests,
            "post",
            side_effect=[
                temporary_failure,
                successful_response
            ]
        ) as mock_post,

        patch.object(
            api_clients.time,
            "sleep"
        )
    ):

        result = api_clients.search_tavily(
            "What is Random Forest?"
        )

        assert mock_post.call_count == 2

        assert len(result["results"]) == 1

    print("First attempt: HTTP 503")

    print("Second attempt: successful response")

    print("Tavily retry test passed!")


# ==============================
# Test persistent Tavily timeout
# ==============================

def test_tavily_timeout():

    print("\n=== TAVILY TIMEOUT TEST ===")

    with (
        patch.object(
            api_clients,
            "TAVILY_API_KEY",
            "test-key"
        ),

        patch.object(
            api_clients,
            "TAVILY_MAX_ATTEMPTS",
            2
        ),

        patch.object(
            api_clients.requests,
            "post",
            side_effect=requests.exceptions.Timeout
        ) as mock_post,

        patch.object(
            api_clients.time,
            "sleep"
        )
    ):

        try:

            api_clients.search_tavily(
                "What is Random Forest?"
            )

        except TimeoutError:

            assert mock_post.call_count == 2

            print("Timeout handled successfully.")

            print("Maximum attempts respected.")

        else:

            raise AssertionError(
                "Expected TimeoutError."
            )

    print("Tavily timeout test passed!")


# ==============================
# Test partial tool failure
# ==============================

def test_partial_tool_failure():

    print("\n=== PARTIAL TOOL FAILURE TEST ===")

    # Avoid initializing real models and services

    nodes = AgentNodes.__new__(AgentNodes)

    # Simulate successful document retrieval

    document_tool = Mock()

    document_tool.invoke.return_value = [
        {
            "rank": 1,
            "source_type": "document",
            "source": "machine_learning.pdf",
            "page": 1,
            "content": (
                "Random Forest is an ensemble "
                "learning method."
            ),
            "url": None
        }
    ]

    # Simulate failed web retrieval

    web_tool = Mock()

    web_tool.invoke.side_effect = TimeoutError(
        "Simulated Tavily timeout"
    )

    # Register simulated tools

    nodes.registered_tools = {
        "document_retrieval": document_tool,
        "web_search": web_tool
    }

    state = create_initial_state(
        "Explain Random Forest."
    )

    state["tool_requests"] = [
        {
            "tool_name": "document_retrieval",
            "query": "Random Forest"
        },
        {
            "tool_name": "web_search",
            "query": "Random Forest"
        }
    ]

    # Execute selected tools

    result = nodes.execute_selected_tools(
        state
    )

    # Verify that both tools were called

    document_tool.invoke.assert_called_once()

    web_tool.invoke.assert_called_once()

    # Verify successful document retrieval

    assert len(result["local_results"]) == 1

    # Verify failed web retrieval

    assert result["web_results"] == []

    # Verify controlled tool error

    assert (
        "web_search: REQUEST_TIMEOUT"
        in result["tool_errors"]
    )

    print("Document retrieval preserved.")

    print("Web failure handled.")

    print("Partial tool failure test passed!")


# ==============================
# Main
# ==============================

def main():

    test_graph_errors()

    test_tavily_retry()

    test_tavily_timeout()

    test_partial_tool_failure()

    print("\n" + "=" * 60)

    print("All API failure tests passed!")

    print("=" * 60)


if __name__ == "__main__":

    main()