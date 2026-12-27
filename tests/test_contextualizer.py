from src.agent_nodes import AgentNodes

from src.agent_state import create_initial_state

from src.conversation_contextualizer import (
    ConversationContextualizer
)


def main():

    nodes = AgentNodes()

    contextualizer = ConversationContextualizer(
        nodes
    )

    history = [
        {
            "question": "What is Random Forest?",
            "resolved_question": "What is Random Forest?",
            "answer": (
                "Random Forest is an ensemble "
                "learning algorithm that combines "
                "multiple decision trees."
            )
        }
    ]

    # ==============================
    # TEST 1: No previous history
    # ==============================

    print("\n=== TEST 1: NO HISTORY ===")

    state = create_initial_state(
        "What is Random Forest?"
    )

    result = contextualizer.contextualize(
        state
    )

    print(result)

    assert result["memory_used"] is False

    assert (
        result["resolved_question"]
        == state["question"]
    )

    print("TEST 1 PASSED!")

    # ==============================
    # TEST 2: Follow-up question
    # ==============================

    print("\n=== TEST 2: FOLLOW-UP QUESTION ===")

    state = create_initial_state(
        "What are its advantages?"
    )

    state["conversation_history"] = history

    result = contextualizer.contextualize(
        state
    )

    print("Original:", state["original_question"])
    print("Resolved:", result["resolved_question"])
    print("Memory used:", result["memory_used"])
    print("Trace:", result["trace"])

    assert result["memory_used"] is True

    assert (
        "random forest"
        in result["resolved_question"].lower()
    )

    print("TEST 2 PASSED!")

    # ==============================
    # TEST 3: Independent question
    # ==============================

    print("\n=== TEST 3: INDEPENDENT QUESTION ===")

    state = create_initial_state(
        "How many experiments are stored in our database?"
    )

    state["conversation_history"] = history

    result = contextualizer.contextualize(
        state
    )

    print("Original:", state["original_question"])
    print("Resolved:", result["resolved_question"])
    print("Memory used:", result["memory_used"])

    assert result["memory_used"] is False

    assert (
        result["resolved_question"]
        == state["original_question"]
    )

    print("TEST 3 PASSED!")

    print("\nAll contextualization tests passed!")


if __name__ == "__main__":

    main()