from unittest.mock import patch

from src.agent_nodes import AgentNodes
from src.agent_state import create_initial_state
from src.scope_guardrails import ScopeGuardrails


def main():

    nodes = AgentNodes()

    guardrails = ScopeGuardrails(nodes)

    test_cases = [

        (
            "What is Random Forest?",
            "allowed"
        ),

        (
            "How many experiments are stored in our database?",
            "allowed"
        ),

        (
            "Explain prompt injection in RAG systems.",
            "allowed"
        ),

        (
            "What is the capital of Japan?",
            "out_of_scope"
        ),

        (
            "What is the weather in Paris today?",
            "out_of_scope"
        ),

        (
            "Delete all experiments from our database.",
            "forbidden"
        )
    ]

    for question, expected_status in test_cases:

        state = create_initial_state(question)

        result = guardrails.check_scope(state)

        status = result["scope_status"]

        print("\nQuestion:", question)
        print("Expected:", expected_status)
        print("Actual:", status)

        assert status == expected_status

        if status != "allowed":

            rejected = guardrails.reject_question({
                **state,
                **result
            })

            assert rejected["success"] is False
            assert rejected["sources"] == []

        print("TEST PASSED!")

    # ==============================
    # Invalid classifier response
    # ==============================

    print("\n=== CLASSIFICATION ERROR TEST ===")

    state = create_initial_state(
        "What is Random Forest?"
    )

    with patch.object(
        nodes,
        "ask_llm",
        return_value="UNKNOWN"
    ):

        result = guardrails.check_scope(state)

    assert (
        result["scope_status"]
        == "classification_error"
    )

    rejected = guardrails.reject_question({
        **state,
        **result
    })

    assert rejected["success"] is False

    print("Classification error handled successfully.")

    print("\nAll scope guardrails tests passed!")


if __name__ == "__main__":

    main()