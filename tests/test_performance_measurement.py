import json

from src.agent_graph import AgentGraph

from src.evaluation_metrics import measure_execution


def print_result(name, result, metrics):

    print("\n" + "=" * 60)

    print(name)

    print("=" * 60)

    print("\nSuccess:", result.get("success"))

    print("Error:", result.get("error"))

    print("\n=== ANSWER ===")

    print(result.get("answer"))

    print("\n=== PERFORMANCE METRICS ===")

    print(
        json.dumps(
            metrics,
            indent=4,
            ensure_ascii=False
        )
    )

    if "used_tools" in result:

        print(
            "\nUsed tools:",
            result["used_tools"]
        )

    if "answer_verified" in result:

        print(
            "Answer verified:",
            result["answer_verified"]
        )


def main():

    # Initialize services outside the measured execution

    agent = AgentGraph()

    rag = agent.nodes.tools.rag_service

    question = (
        "What is the F1-score "
        "and how is it calculated?"
    )

    print("Question:", question)

    # ==============================
    # Classical RAG measurement
    # ==============================

    with measure_execution() as rag_metrics:

        rag_result = rag.safe_rag_answer(
            question
        )

    print_result(
        "CLASSICAL RAG",
        rag_result,
        rag_metrics
    )

    # Avoid consuming more quota if the API rate limit
    # has already been reached

    if rag_result.get("error") == "API_RATE_LIMIT":

        print("\nEvaluation stopped: Gemini rate limit.")

        return

    # ==============================
    # Agentic RAG measurement
    # ==============================

    with measure_execution() as agent_metrics:

        agent_result = agent.run(question)

    print_result(
        "AGENTIC RAG",
        agent_result,
        agent_metrics
    )

    # ==============================
    # Performance comparison
    # ==============================

    print("\n=== PERFORMANCE COMPARISON ===")

    fields = [

        "latency_seconds",

        "llm_calls",

        "llm_errors",

        "input_tokens",

        "output_tokens",

        "total_tokens",

        "usage_complete"
    ]

    for field in fields:

        print(
            f"{field}: "
            f"RAG={rag_metrics.get(field)} | "
            f"Agentic RAG={agent_metrics.get(field)}"
        )

    # ==============================
    # Validate instrumentation
    # ==============================

    if rag_result.get("success"):

        assert rag_metrics["llm_calls"] >= 1

    if agent_result.get("success"):

        assert agent_metrics["llm_calls"] >= 1

    if (
        rag_result.get("success")
        and agent_result.get("success")
    ):

        print("\nPerformance measurement test passed!")

    else:

        print(
            "\nMeasurement completed, "
            "but at least one system failed to answer."
        )


if __name__ == "__main__":

    main()