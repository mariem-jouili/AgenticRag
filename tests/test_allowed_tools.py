from unittest.mock import Mock
from types import SimpleNamespace

from src.agent_nodes import AgentNodes
from src.agent_planner import AgentPlanner
from src.agent_state import create_initial_state


# ==============================
# TEST 1: Planner restrictions
# ==============================

def test_planner_restrictions():

    print("\n=== TEST 1: PLANNER RESTRICTIONS ===")

    planner = AgentPlanner.__new__(AgentPlanner)

    planner.tool_names = {
        "document_retrieval"
    }

    planner.router = Mock()

    planner.router.invoke.return_value = SimpleNamespace(
        tool_calls=[
            {
                "name": "document_retrieval",
                "args": {
                    "query": "Random Forest"
                }
            },
            {
                "name": "sql_retrieval",
                "args": {
                    "query": "How many experiments are stored?"
                }
            },
            {
                "name": "web_search",
                "args": {
                    "query": "Random Forest algorithm"
                }
            }
        ]
    )

    state = create_initial_state(
        "What is Random Forest?"
    )

    state["scope_status"] = "allowed"

    result = planner.plan(state)

    print("Selected tools:", result["selected_tools"])

    assert result["selected_tools"] == [
        "document_retrieval"
    ]

    assert len(result["tool_requests"]) == 1

    print("Disabled tools rejected by planner.")

    print("TEST 1 PASSED!")


# ==============================
# TEST 2: Execution restrictions
# ==============================

def test_execution_restrictions():

    print("\n=== TEST 2: EXECUTION RESTRICTIONS ===")

    nodes = AgentNodes.__new__(AgentNodes)

    # Prevent direct external service calls

    nodes.tools = Mock()

    document_tool = Mock()

    document_tool.invoke.return_value = [
        {
            "rank": 1,
            "source_type": "document",
            "source": "machine_learning.pdf",
            "page": 1,
            "content": (
                "Random Forest combines decision trees."
            ),
            "url": None
        }
    ]

    nodes.registered_tools = {
        "document_retrieval": document_tool
    }

    state = create_initial_state(
        "What is Random Forest?"
    )

    state["scope_status"] = "allowed"

    # Simulate requests containing disabled tools

    state["tool_requests"] = [
        {
            "tool_name": "document_retrieval",
            "query": "Random Forest"
        },
        {
            "tool_name": "sql_retrieval",
            "query": "How many experiments are stored?"
        },
        {
            "tool_name": "web_search",
            "query": "Random Forest"
        }
    ]

    result = nodes.execute_selected_tools(
        state
    )

    assert len(result["local_results"]) == 1

    assert result["sql_results"] == []

    assert result["web_results"] == []

    assert result["used_tools"] == [
        "document_retrieval"
    ]

    document_tool.invoke.assert_called_once()

    assert nodes.tools.mock_calls == []

    print("Document retrieval authorized.")

    print("SQL retrieval blocked.")

    print("Web search blocked.")

    print("TEST 2 PASSED!")


# ==============================
# Main
# ==============================

if __name__ == "__main__":

    test_planner_restrictions()

    test_execution_restrictions()

    print("\n" + "=" * 60)

    print("All tool restriction tests passed!")

    print("=" * 60)