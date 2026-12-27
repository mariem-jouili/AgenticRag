from src.conversation_memory import ConversationMemory


def main():

    memory = ConversationMemory(max_turns=2)

    # ==============================
    # TEST 1: Store verified answer
    # ==============================

    memory.remember(
        thread_id="user_1",
        question="What is Random Forest?",
        resolved_question="What is Random Forest?",
        answer="Random Forest combines decision trees.",
        verified=True
    )

    assert memory.count("user_1") == 1

    print("TEST 1 PASSED: Verified answer stored.")

    # ==============================
    # TEST 2: Reject unverified answer
    # ==============================

    stored = memory.remember(
        thread_id="user_1",
        question="How many experiments?",
        resolved_question="How many experiments?",
        answer="999 experiments.",
        verified=False
    )

    assert stored is False
    assert memory.count("user_1") == 1

    print("TEST 2 PASSED: Unverified answer rejected.")

    # ==============================
    # TEST 3: Limited memory
    # ==============================

    for number in range(2, 4):

        memory.remember(
            thread_id="user_1",
            question=f"Question {number}",
            resolved_question=f"Question {number}",
            answer=f"Answer {number}",
            verified=True
        )

    history = memory.get_history("user_1")

    assert len(history) == 2

    assert history[0]["question"] == "Question 2"
    assert history[1]["question"] == "Question 3"

    print("TEST 3 PASSED: Memory limit respected.")

    # ==============================
    # TEST 4: Conversation isolation
    # ==============================

    assert memory.count("user_2") == 0

    memory.remember(
        thread_id="user_2",
        question="What is MLOps?",
        resolved_question="What is MLOps?",
        answer="MLOps manages ML model lifecycles.",
        verified=True
    )

    assert memory.count("user_1") == 2
    assert memory.count("user_2") == 1

    print("TEST 4 PASSED: Conversations isolated.")

    # ==============================
    # TEST 5: Clear memory
    # ==============================

    memory.clear("user_1")

    assert memory.count("user_1") == 0
    assert memory.count("user_2") == 1

    print("TEST 5 PASSED: Conversation cleared.")

    print("\nAll conversation memory tests passed!")


if __name__ == "__main__":

    main()