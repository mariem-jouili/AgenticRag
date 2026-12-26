from src.agent_graph import AgentGraph
from src.config import (
    TOP_K,
    WEB_TOP_K,
    MAX_QUERY_REWRITES
)

agent = AgentGraph()

questions = [
    "What is backpropagation in deep learning?",
    "What is overfitting in machine learning?"
]

for index, question in enumerate(questions, start=1):

    print("\n" + "=" * 60)
    print(f"TEST {index}")
    print("=" * 60)

    # Execute LangGraph
    result = agent.run(question)

    # Question
    print("\nQuestion:", result["question"])

    # Execution trace
    print("\n=== EXECUTION TRACE ===")

    for step in result["trace"]:
        print("-", step)

    # Final answer
    print("\n=== ANSWER ===")
    print(result["answer"])

    # Sources
    print("\n=== SOURCES ===")

    for source_id, source in enumerate(
        result["sources"], start=1
    ):

        print(f"[S{source_id}] {source['source']}")

        if source["source_type"] == "document":
            print("Page:", source["page"])

        else:
            print("URL:", source["url"])

    # Statistics
    print("\n=== STATISTICS ===")
    print("Success:", result["success"])
    print("Local results:", len(result["local_results"]))
    print("Web results:", len(result["web_results"]))
    print("Rewrites:", result["rewrite_count"])
    print("Error:", result["error"])

    # Structural validation
    assert len(result["local_results"]) <= TOP_K
    assert len(result["web_results"]) <= WEB_TOP_K
    assert result["rewrite_count"] <= MAX_QUERY_REWRITES
    assert result["answer"]

    if result["success"]:
        assert result["sources"]

print("\nGraph structure checks passed!")