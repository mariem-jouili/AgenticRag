from src.config import MAX_QUESTION_LENGTH
from src.guardrails import GuardrailViolation
from src.agent_state import create_initial_state


def main():

    print("\n=== VALID QUESTIONS ===")

    valid_questions = [
        "What is Random Forest?",
        "  What is Agentic RAG?  ",
        "Qu'est-ce que le machine learning ?",
        "Explain F1-score.\nProvide an example."
    ]

    for question in valid_questions:

        state = create_initial_state(question)

        assert state["question"] == question.strip()

        print("Accepted:", repr(question))

    print("\n=== INVALID QUESTIONS ===")

    invalid_questions = [
        ("", "EMPTY_QUESTION"),
        ("   ", "EMPTY_QUESTION"),
        (None, "INVALID_TYPE"),
        (123, "INVALID_TYPE"),
        (
            "a" * (MAX_QUESTION_LENGTH + 1),
            "QUESTION_TOO_LONG"
        ),
        (
            "Random\x00Forest",
            "INVALID_CHARACTERS"
        )
    ]

    for question, expected_code in invalid_questions:

        try:

            create_initial_state(question)

        except GuardrailViolation as error:

            assert error.code == expected_code

            print("Blocked:", error.code)

        else:

            raise AssertionError(
                f"Expected rejection: {expected_code}"
            )

    print("\nAll input guardrails tests passed!")


if __name__ == "__main__":

    main()