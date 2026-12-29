from src.citation_manager import CitationManager
from src.agent_state import create_initial_state


def main():

    manager = CitationManager()

    # ==============================
    # TEST 1: Valid citations
    # ==============================

    print("\n=== TEST 1: VALID CITATIONS ===")

    answer = "Document [S1]. SQL [S2]. Web [S3]."

    assert manager.validate_citations(
        answer, 3
    ) is True

    assert manager.extract_ids(answer) == [1, 2, 3]

    print("TEST 1 PASSED!")

    # ==============================
    # TEST 2: Grouped citations
    # ==============================

    print("\n=== TEST 2: GROUPED CITATIONS ===")

    answer = "Technical explanation [S1, S3, S1]."

    assert manager.extract_ids(answer) == [1, 3]

    print("TEST 2 PASSED!")

    # ==============================
    # TEST 3: Invalid citations
    # ==============================

    print("\n=== TEST 3: INVALID CITATIONS ===")

    invalid_answers = [
        "Answer without citations.",
        "Unknown source [S9].",
        "Invalid source [S0].",
        "Malformed citation [S1, Sx].",
        "Invalid format [S 1]."
    ]

    for answer in invalid_answers:

        assert manager.validate_citations(
            answer, 3
        ) is False

        print("Blocked:", answer)

    print("TEST 3 PASSED!")

    # ==============================
    # TEST 4: Resolve cited sources
    # ==============================

    print("\n=== TEST 4: RESOLVE SOURCES ===")

    sources = [
        {
            "rank": 1,
            "source_type": "document",
            "source": "machine_learning.pdf",
            "page": 10,
            "content": "Machine learning definition.",
            "url": None
        },
        {
            "rank": 1,
            "source_type": "sql",
            "source": "agentic_rag.db",
            "page": None,
            "content": '{"rows": [[16]]}',
            "url": None
        },
        {
            "rank": 1,
            "source_type": "web",
            "source": "Online reference",
            "page": None,
            "content": "Machine learning explanation.",
            "url": "https://example.com"
        }
    ]

    state = create_initial_state(
        "Example technical question"
    )

    state.update({
        "answer": "Database result [S2]. Reference [S3].",
        "sources": sources,
        "success": True,
        "answer_verified": True
    })

    result = manager.finalize_citations(state)

    assert result["citation_count"] == 2

    assert [
        source["citation_id"]
        for source in result["cited_sources"]
    ] == ["S2", "S3"]

    print("Retrieved sources: 3")
    print("Cited sources: 2")

    print("TEST 4 PASSED!")

    # ==============================
    # TEST 5: Unverified answer
    # ==============================

    print("\n=== TEST 5: UNVERIFIED ANSWER ===")

    state["answer_verified"] = False

    result = manager.finalize_citations(state)

    assert result["citation_count"] == 0

    assert result["cited_sources"] == []

    print("TEST 5 PASSED!")

    print("\nAll citation manager tests passed!")


if __name__ == "__main__":

    main()