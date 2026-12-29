from unittest.mock import Mock

from src.agent_graph import AgentGraph
from src.conversation_memory import ConversationMemory


class GoogleRateLimitError(Exception):
    pass


def make_agent(stream):

    agent = AgentGraph.__new__(AgentGraph)

    agent.memory = ConversationMemory()
    agent.graph = Mock()

    agent.graph.stream.side_effect = stream

    return agent


def event(state):

    return {
        "type": "values",
        "ns": (),
        "data": state
    }


# ==============================
# TEST 1: Partial execution failure
# ==============================

def test_partial_failure():

    def failing_stream(initial_state, **kwargs):

        yield event({
            **initial_state,
            "scope_status": "allowed",
            "trace": [
                "Scope classification: allowed"
            ]
        })

        yield event({
            **initial_state,
            "scope_status": "allowed",
            "used_tools": ["document_retrieval"],
            "trace": [
                "Scope classification: allowed",
                "Selected tools: ['document_retrieval']",
                "Local search: 4 results"
            ]
        })

        raise GoogleRateLimitError(
            "Simulated rate limit"
        )

    agent = make_agent(failing_stream)

    result = agent.run(
        "What is Random Forest?",
        thread_id="trace_demo"
    )

    assert result["success"] is False
    assert result["error"] == "API_RATE_LIMIT"

    assert (
        "Scope classification: allowed"
        in result["trace"]
    )

    assert (
        "Local search: 4 results"
        in result["trace"]
    )

    assert (
        result["trace"][-1]
        == "Execution stopped: API_RATE_LIMIT"
    )

    assert result["used_tools"] == [
        "document_retrieval"
    ]

    assert result["sources"] == []
    assert result["cited_sources"] == []
    assert result["citation_count"] == 0

    assert agent.get_history("trace_demo") == []

    print("\n=== TEST 1: PARTIAL FAILURE ===")

    for step in result["trace"]:

        print("-", step)

    print("\nTEST 1 PASSED: Execution trace preserved.")


# ==============================
# TEST 2: Successful execution
# ==============================

def test_success():

    source = {
        "rank": 1,
        "source_type": "document",
        "source": "machine_learning.pdf",
        "page": 1,
        "content": (
            "Random Forest is an ensemble "
            "of decision trees."
        ),
        "url": None
    }

    def successful_stream(initial_state, **kwargs):

        yield event(initial_state)

        yield event({
            **initial_state,

            "success": True,
            "answer_verified": True,

            "answer": (
                "Random Forest is an ensemble "
                "of decision trees [S1]."
            ),

            "sources": [source],

            "cited_sources": [
                {
                    **source,
                    "citation_id": "S1"
                }
            ],

            "citation_count": 1,

            "trace": [
                "Final answer generated",
                "Answer verified successfully"
            ]
        })

    agent = make_agent(successful_stream)

    result = agent.run(
        "What is Random Forest?",
        thread_id="trace_demo"
    )

    assert result["success"] is True

    assert result["answer_verified"] is True

    assert result["citation_count"] == 1

    assert len(
        agent.get_history("trace_demo")
    ) == 1

    assert (
        "Conversation memory: verified turn saved"
        in result["trace"]
    )

    print("\n=== TEST 2: SUCCESSFUL EXECUTION ===")

    print("TEST 2 PASSED: Final state preserved.")


# ==============================
# TEST 3: Empty execution stream
# ==============================

def test_empty_stream():

    agent = make_agent(
        lambda *args, **kwargs: iter(())
    )

    result = agent.run(
        "What is Random Forest?"
    )

    assert result["success"] is False

    assert (
        result["error"]
        == "AGENT_EXECUTION_ERROR"
    )

    print("\n=== TEST 3: EMPTY STREAM ===")

    print("TEST 3 PASSED: Empty execution handled.")


# ==============================
# Main
# ==============================

if __name__ == "__main__":

    test_partial_failure()

    test_success()

    test_empty_stream()

    print("\n" + "=" * 60)

    print("All execution trace tests passed!")

    print("=" * 60)