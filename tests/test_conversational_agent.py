import json
import math

from src.agent_graph import AgentGraph


# ==============================
# Display test result
# ==============================

def print_result(result):

    print("\nOriginal question:", result["original_question"])
    print("Resolved question:", result["resolved_question"])
    print("Memory used:", result["memory_used"])
    print("Used tools:", result["used_tools"])
    print("Answer:", result["answer"])
    print("Verified:", result["answer_verified"])

    print("\nExecution trace:")

    for step in result["trace"]:
        print("-", step)


# ==============================
# Verify SQL origin filter
# ==============================

def verify_simulated_filter(result):

    assert result["sql_results"], (
        "No SQL results returned."
    )

    for source in result["sql_results"]:

        content = json.loads(source["content"])

        sql_query = content["sql_query"].lower()

        assert "data_origin" in sql_query, (
            "Missing data origin filter."
        )

        assert "'simulated'" in sql_query, (
            "Simulated experiment constraint lost."
        )

    print("SQL simulated filter preserved.")


# ==============================
# Main tests
# ==============================

def main():

    agent = AgentGraph()

    thread_id = "conversation_1"

    # ==============================
    # TEST 1: First question
    # ==============================

    print("\n=== TEST 1: FIRST QUESTION ===")

    result = agent.run(
        "Which model has the highest average F1-score "
        "in our simulated experiment database?",
        thread_id=thread_id
    )

    print_result(result)

    assert result["success"] is True
    assert result["answer_verified"] is True
    assert result["memory_used"] is False

    assert "random forest" in result["answer"].lower()

    assert "sql_retrieval" in result["used_tools"]

    verify_simulated_filter(result)

    assert len(agent.get_history(thread_id)) == 1

    print("\nTEST 1 PASSED!")

    # ==============================
    # TEST 2: Follow-up question
    # ==============================

    print("\n=== TEST 2: FOLLOW-UP QUESTION ===")

    result = agent.run(
        "What is its average F1-score?",
        thread_id=thread_id
    )

    print_result(result)

    assert result["success"] is True
    assert result["answer_verified"] is True
    assert result["memory_used"] is True

    # Verify conversational reference

    assert (
        "random forest"
        in result["resolved_question"].lower()
    )

    # Verify preservation of simulated constraint

    assert (
        "simulated"
        in result["resolved_question"].lower()
    ), "The simulated constraint was lost."

    assert "sql_retrieval" in result["used_tools"]

    verify_simulated_filter(result)

    # Verify the actual SQL result

    sql_values = []

    for source in result["sql_results"]:

        content = json.loads(source["content"])

        for row in content["rows"]:

            for value in row:

                if isinstance(value, (int, float)):

                    sql_values.append(value)

    assert any(
        math.isclose(
            value,
            0.9175,
            rel_tol=0,
            abs_tol=1e-6
        )
        for value in sql_values
    ), "Incorrect average F1-score."

    assert len(agent.get_history(thread_id)) == 2

    print("\nTEST 2 PASSED!")

    # ==============================
    # TEST 3: Conversation isolation
    # ==============================

    print("\n=== TEST 3: CONVERSATION ISOLATION ===")

    second_thread = "conversation_2"

    assert agent.get_history(second_thread) == []

    result = agent.run(
        "How many experiments are stored in our database?",
        thread_id=second_thread
    )

    print_result(result)

    assert result["success"] is True
    assert result["answer_verified"] is True
    assert result["memory_used"] is False
    assert result["conversation_history"] == []

    assert len(agent.get_history(thread_id)) == 2
    assert len(agent.get_history(second_thread)) == 1

    print("\nTEST 3 PASSED!")

    # ==============================
    # TEST 4: Clear memory
    # ==============================

    print("\n=== TEST 4: CLEAR MEMORY ===")

    agent.clear_memory(thread_id)

    assert agent.get_history(thread_id) == []

    assert len(
        agent.get_history(second_thread)
    ) == 1

    print("Conversation 1 cleared.")
    print("Conversation 2 preserved.")

    print("\nTEST 4 PASSED!")

    # ==============================
    # Final summary
    # ==============================

    print("\n" + "=" * 60)
    print("All conversational agent tests passed!")
    print("=" * 60)


if __name__ == "__main__":

    main()