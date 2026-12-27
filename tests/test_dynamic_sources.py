import re

from src.agent_graph import AgentGraph


def main():

    agent = AgentGraph()

    test_cases = [
        {
            "name": "DOCUMENT + SQL",
            "question": (
                "Using local PDF documents, explain F1-score "
                "and report the average F1-score of Random Forest "
                "in our simulated experiment database."
            ),
            "expected_tools": {
                "document_retrieval",
                "sql_retrieval"
            }
        },
        {
            "name": "DOCUMENT + WEB",
            "question": (
                "Using local PDF documents, explain how PyTorch "
                "autograd works, and use web search to find "
                "an online reference about it."
            ),
            "expected_tools": {
                "document_retrieval",
                "web_search"
            }
        },
        {
            "name": "SQL + WEB",
            "question": (
                "How many experiments are stored in our database? "
                "Also use web search to explain experimental "
                "reproducibility in machine learning."
            ),
            "expected_tools": {
                "sql_retrieval",
                "web_search"
            }
        },
        {
            "name": "DOCUMENT + SQL + WEB",
            "question": (
                "Using local PDF documents, define F1-score. "
                "Calculate the average F1-score of Random Forest "
                "in our simulated experiment database. "
                "Use web search to provide an additional "
                "online reference explaining F1-score."
            ),
            "expected_tools": {
                "document_retrieval",
                "sql_retrieval",
                "web_search"
            }
        }
    ]

    tool_source_mapping = {
        "document_retrieval": "document",
        "sql_retrieval": "sql",
        "web_search": "web"
    }

    passed = 0
    failed = 0

    for index, test in enumerate(test_cases, start=1):

        print("\n" + "=" * 70)
        print(f"TEST {index}: {test['name']}")
        print("=" * 70)

        print("\nQuestion:")
        print(test["question"])

        try:

            result = agent.run(test["question"])

            used_tools = set(result.get("used_tools", []))

            sources = result.get("sources", [])

            expected_source_types = {
                tool_source_mapping[tool]
                for tool in test["expected_tools"]
            }

            actual_source_types = {
                source["source_type"]
                for source in sources
            }

            print("\n=== SELECTED TOOLS ===")
            print(result.get("selected_tools", []))

            print("\n=== USED TOOLS ===")
            print(result.get("used_tools", []))

            print("\n=== EXECUTION TRACE ===")

            for step in result.get("trace", []):
                print("-", step)

            print("\n=== SQL QUERIES ===")

            for query in result.get("sql_queries", []):
                print(query)

            print("\n=== ANSWER ===")
            print(result.get("answer", ""))

            print("\n=== SOURCES ===")

            for rank, source in enumerate(sources, start=1):

                print(
                    f"[S{rank}] "
                    f"{source['source_type'].upper()} | "
                    f"{source['source']}"
                )

                if source.get("page") is not None:
                    print("Page:", source["page"])

                if source.get("url"):
                    print("URL:", source["url"])

            print("\n=== STATISTICS ===")

            print("Success:", result.get("success"))
            print("Local results:", len(result.get("local_results", [])))
            print("SQL results:", len(result.get("sql_results", [])))
            print("SQL rows:", result.get("sql_row_count", 0))
            print("Web results:", len(result.get("web_results", [])))
            print("Rewrites:", result.get("rewrite_count", 0))
            print("Error:", result.get("error"))
            print("Tool errors:", result.get("tool_errors", []))

            # Verify tools execution
            assert test["expected_tools"].issubset(used_tools), (
                "Missing required tools."
            )

            # Verify successful execution
            assert result.get("success"), (
                "Agent failed to generate an answer."
            )

            # Verify source combination
            assert expected_source_types.issubset(actual_source_types), (
                "Missing required source types."
            )

            # Verify citations
            citation_groups = re.findall(
                r"\[\s*(S\d+(?:\s*,\s*S\d+)*)\s*\]",
                result["answer"]
            )

            cited_ids = {
                int(number)
                for group in citation_groups
                for number in re.findall(r"S(\d+)", group)
            }

            assert cited_ids, "No citations found."

            assert all(
                1 <= source_id <= len(sources)
                for source_id in cited_ids
            ), "Invalid citation identifiers."

            # Verify that the answer cites every required source type
            cited_source_types = {
                sources[source_id - 1]["source_type"]
                for source_id in cited_ids
            }

            assert expected_source_types.issubset(cited_source_types), (
                "The answer does not cite all required source types."
            )

            passed += 1

            print("\nTEST PASSED!")

        except Exception as error:

            failed += 1

            print("\nTEST FAILED:", str(error))

    print("\n" + "=" * 70)
    print("FINAL TEST SUMMARY")
    print("=" * 70)

    print("Total tests:", len(test_cases))
    print("Passed:", passed)
    print("Failed:", failed)

    if failed:
        raise SystemExit(1)

    print("\nAll dynamic source tests passed!")


if __name__ == "__main__":

    main()