from unittest.mock import Mock
from types import SimpleNamespace

from src.agent_planner import AgentPlanner
from src.agent_state import create_initial_state


# ==============================
# Create simulated planner
# ==============================

def create_mock_planner(tool_calls=None):

    planner = AgentPlanner.__new__(AgentPlanner)

    planner.tool_names = {
        "document_retrieval",
        "sql_retrieval",
        "web_search"
    }

    planner.router = Mock()

    planner.router.invoke.return_value = SimpleNamespace(
        tool_calls=tool_calls or []
    )

    return planner


# ==============================
# TEST 1: Document + Web fallback
# ==============================

def test_document_web_fallback():

    print("\n=== TEST 1: DOCUMENT + WEB FALLBACK ===")

    planner = create_mock_planner()

    state = create_initial_state(
        "Using local PDF documents, explain PyTorch "
        "autograd and provide an online reference."
    )

    state.update({

        "scope_status": "allowed",

        "context_sufficient": False,

        "rewrite_count": 1,

        "query": (
            "PyTorch autograd automatic differentiation "
            "computational graph backward propagation"
        ),

        "selected_tools": [
            "document_retrieval",
            "web_search"
        ],

        "used_tools": [
            "document_retrieval",
            "web_search"
        ],

        "tool_requests": [
            {
                "tool_name": "document_retrieval",
                "query": "PyTorch autograd"
            },
            {
                "tool_name": "web_search",
                "query": "PyTorch autograd documentation"
            }
        ]
    })

    result = planner.plan(state)

    print("Selected tools:", result["selected_tools"])

    print("Tool requests:", result["tool_requests"])

    for step in result["trace"]:

        print("-", step)

    assert result["selected_tools"] == [
        "document_retrieval",
        "web_search"
    ]

    assert len(result["tool_requests"]) == 2

    assert all(
        request["query"] == state["query"]
        for request in result["tool_requests"]
    )

    planner.router.invoke.assert_called_once()

    print("TEST 1 PASSED!")


# ==============================
# TEST 2: Preserve SQL constraints
# ==============================

def test_sql_constraints():

    print("\n=== TEST 2: SQL FILTER PRESERVATION ===")

    planner = create_mock_planner()

    original_query = (
        "What is the average F1-score of Random Forest "
        "in our simulated experiment database?"
    )

    state = create_initial_state(
        original_query
    )

    state.update({

        "scope_status": "allowed",

        "context_sufficient": False,

        "rewrite_count": 1,

        "query": "Random Forest model performance",

        "selected_tools": [
            "sql_retrieval"
        ],

        "used_tools": [
            "sql_retrieval"
        ],

        "tool_requests": [
            {
                "tool_name": "sql_retrieval",
                "query": original_query
            }
        ]
    })

    result = planner.plan(state)

    assert result["selected_tools"] == [
        "sql_retrieval"
    ]

    query = result["tool_requests"][0]["query"]

    assert query == original_query

    assert "simulated" in query.lower()

    print("SQL query request:", query)

    print("Simulated filter preserved.")

    print("TEST 2 PASSED!")


# ==============================
# TEST 3: No fallback on initial plan
# ==============================

def test_initial_empty_planning():

    print("\n=== TEST 3: INITIAL EMPTY PLANNING ===")

    planner = create_mock_planner()

    state = create_initial_state(
        "What is Random Forest?"
    )

    state["scope_status"] = "allowed"

    result = planner.plan(state)

    assert result["selected_tools"] == []

    assert result["tool_requests"] == []

    assert not any(
        "Planner fallback" in step
        for step in result["trace"]
    )

    print("No unauthorized fallback.")

    print("TEST 3 PASSED!")


# ==============================
# TEST 4: Scope guardrails
# ==============================

def test_forbidden_fallback():

    print("\n=== TEST 4: FORBIDDEN FALLBACK ===")

    planner = create_mock_planner()

    state = create_initial_state(
        "What is Random Forest?"
    )

    state.update({

        "scope_status": "forbidden",

        "rewrite_count": 1,

        "selected_tools": [
            "sql_retrieval"
        ],

        "used_tools": [
            "sql_retrieval"
        ],

        "tool_requests": [
            {
                "tool_name": "sql_retrieval",
                "query": "How many experiments are stored?"
            }
        ]
    })

    result = planner.plan(state)

    assert result["selected_tools"] == []

    assert result["tool_requests"] == []

    planner.router.invoke.assert_not_called()

    print("Forbidden request blocked before planning.")

    print("TEST 4 PASSED!")


# ==============================
# TEST 5: Normal planning
# ==============================

def test_normal_planning():

    print("\n=== TEST 5: NORMAL PLANNING ===")

    planner = create_mock_planner([
        {
            "name": "document_retrieval",
            "args": {
                "query": "Random Forest algorithm"
            }
        }
    ])

    state = create_initial_state(
        "What is Random Forest?"
    )

    state["scope_status"] = "allowed"

    result = planner.plan(state)

    assert result["selected_tools"] == [
        "document_retrieval"
    ]

    assert len(result["tool_requests"]) == 1

    assert not any(
        "Planner fallback" in step
        for step in result["trace"]
    )

    print("Normal planning preserved.")

    print("TEST 5 PASSED!")


# ==============================
# Main
# ==============================

def main():

    test_document_web_fallback()

    test_sql_constraints()

    test_initial_empty_planning()

    test_forbidden_fallback()

    test_normal_planning()

    print("\n" + "=" * 60)

    print("All planner retry tests passed!")

    print("=" * 60)


if __name__ == "__main__":

    main()