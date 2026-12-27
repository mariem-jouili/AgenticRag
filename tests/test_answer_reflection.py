import json
import re

from unittest.mock import patch

from src.agent_graph import AgentGraph
from src.agent_state import create_initial_state
from src.config import MAX_ANSWER_REVISIONS


def build_test_state(answer):

    state = create_initial_state(
        "How many experiments are stored in our database?"
    )

    # Reference evidence from the validated SQL result

    source = {
        "rank": 1,
        "source_type": "sql",
        "source": "agentic_rag.db",
        "page": None,
        "url": None,
        "content": json.dumps({
            "sql_query": "SELECT COUNT(*) FROM experiments;",
            "columns": ["COUNT(*)"],
            "rows": [[16]],
            "row_count": 1,
            "truncated": False,
            "note": "Experiment results are simulated."
        })
    }

    state.update({
        "answer": answer,
        "success": True,
        "context_sufficient": True,
        "sql_results": [source],
        "sources": [source],
        "sql_row_count": 1
    })

    return state


def print_result(result):

    print("\nAnswer:", result.get("answer"))
    print("Verified:", result.get("answer_verified"))
    print("Revisions:", result.get("reflection_count"))
    print("Success:", result.get("success"))
    print("Error:", result.get("error"))

    print("\nExecution trace:")

    for step in result.get("trace", []):
        print("-", step)


def main():

    agent = AgentGraph()
    reflection = agent.reflection

    correct_answer = (
        "There are 16 simulated experiments "
        "stored in the database [S1]."
    )

    incorrect_answer = (
        "There are 999 simulated experiments "
        "stored in the database [S1]."
    )

    # ==============================
    # Test 1: Correct answer
    # ==============================

    print("\n=== TEST 1: CORRECT ANSWER ===")

    state = build_test_state(correct_answer)

    result = reflection.reflect(state)

    print_result(result)

    assert result["answer_verified"] is True
    assert result["success"] is True
    assert result["reflection_count"] == 0

    print("\nTEST 1 PASSED!")

    # ==============================
    # Test 2: Incorrect answer
    # ==============================

    print("\n=== TEST 2: INCORRECT ANSWER ===")

    state = build_test_state(incorrect_answer)

    print("Original answer:", state["answer"])

    result = reflection.reflect(state)

    print_result(result)

    assert result["answer_verified"] is True
    assert result["success"] is True
    assert result["reflection_count"] >= 1
    assert result["reflection_count"] <= MAX_ANSWER_REVISIONS

    assert re.search(
        r"\b16\b",
        result["answer"]
    )

    assert "999" not in result["answer"]

    print("\nTEST 2 PASSED!")

    # ==============================
    # Test 3: Controlled failure
    # ==============================

    print("\n=== TEST 3: CONTROLLED FAILURE ===")

    state = build_test_state(incorrect_answer)

    # Simulate persistent verification failure

    with patch.object(
        reflection,
        "review_answer",
        return_value=(
            False,
            "Incorrect numerical result."
        )
    ):

        with patch.object(
            reflection,
            "revise_answer",
            return_value=incorrect_answer
        ):

            result = reflection.reflect(state)

    print_result(result)

    assert result["answer_verified"] is False
    assert result["success"] is False
    assert result["reflection_count"] == MAX_ANSWER_REVISIONS
    assert result["error"] == "Answer verification failed"
    assert "999" not in result["answer"]

    print("\nTEST 3 PASSED!")

    # ==============================
    # Test 4: Generation failure
    # ==============================

    print("\n=== TEST 4: GENERATION FAILURE ===")

    state = create_initial_state(
        "Unknown technical question"
    )

    state["success"] = False

    result = reflection.reflect(state)

    assert result["answer_verified"] is None

    assert (
        "Reflection skipped: generation unsuccessful"
        in result["trace"]
    )

    print("Reflection skipped successfully.")

    print("\nTEST 4 PASSED!")

    # ==============================
    # Final summary
    # ==============================

    print("\n" + "=" * 60)
    print("All reflection tests passed!")
    print("=" * 60)


if __name__ == "__main__":

    main()