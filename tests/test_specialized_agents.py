"""Offline tests for specialized retrieval agents."""

from unittest.mock import Mock

from src.guardrails import GuardrailViolation
from src.specialized_agents import DocumentAgent, SQLAgent, WebAgent


def test_document_agent():

    docs = [{"source_type": "document", "content": "Random Forest"}]
    invoke = Mock(return_value=docs)
    llm = Mock()

    result = DocumentAgent(invoke, llm).run("What is Random Forest?")

    assert result.data == docs
    assert result.tool_name == "document_retrieval"
    invoke.assert_called_once_with(
        "document_retrieval", "What is Random Forest?"
    )
    llm.assert_not_called()
    print("TEST 1 PASSED: Document Agent uses only document retrieval.")


def test_sql_agent():

    question = "Average F1-score of Random Forest in simulated experiments?"
    payload = {"success": True, "rows": [[0.9175]], "row_count": 1}
    invoke = Mock(return_value=payload)
    llm = Mock()

    result = SQLAgent(invoke, llm).run(question)

    assert result.data == payload
    invoke.assert_called_once_with("sql_retrieval", question)
    llm.assert_not_called()
    print("TEST 2 PASSED: SQL Agent preserves the original query and filters.")


def test_web_retry():

    question = "Recent machine learning research in 2026"
    evidence = [{"source_type": "web", "content": "Research reference"}]
    invoke = Mock(side_effect=[[], evidence])
    llm = Mock(return_value="machine learning research survey")

    result = WebAgent(invoke, llm).run(question)

    assert result.data == evidence
    assert len(result.queries) == 2
    assert question in result.queries[1]
    assert "2026" in result.queries[1]
    assert invoke.call_count == 2
    assert all(
        call.args[0] == "web_search"
        for call in invoke.call_args_list
    )
    llm.assert_called_once()
    print("TEST 3 PASSED: Web Agent retries once and preserves the original query.")


def test_retry_limit():

    invoke = Mock(return_value=[])
    llm = Mock(return_value="ensemble classifiers")

    result = DocumentAgent(invoke, llm).run("What is Random Forest?")

    assert result.data == []
    assert invoke.call_count == 2
    llm.assert_called_once()
    print("TEST 4 PASSED: Retry limit respected.")


def test_input_validation():

    invoke = Mock()
    llm = Mock()

    try:
        DocumentAgent(invoke, llm).run("")
    except GuardrailViolation:
        invoke.assert_not_called()
        llm.assert_not_called()
    else:
        raise AssertionError("Empty question must be blocked.")

    print("TEST 5 PASSED: Invalid input blocked before retrieval.")


def test_sql_failure_preserved():

    question = "How many simulated experiments are stored?"
    payload = {"success": False, "error": "SQL retrieval failed"}
    invoke = Mock(return_value=payload)
    llm = Mock()

    result = SQLAgent(invoke, llm).run(question)

    assert result.data == payload
    invoke.assert_called_once_with("sql_retrieval", question)
    llm.assert_not_called()
    print("TEST 6 PASSED: SQL failure preserved without additional calls.")


def test_invalid_refinement():

    invoke = Mock(return_value=[])
    llm = Mock(return_value="")

    result = WebAgent(invoke, llm).run("Find machine learning research.")

    assert result.data == []
    invoke.assert_called_once()
    llm.assert_called_once()
    print("TEST 7 PASSED: Invalid refinement rejected.")


def main():

    test_document_agent()
    test_sql_agent()
    test_web_retry()
    test_retry_limit()
    test_input_validation()
    test_sql_failure_preserved()
    test_invalid_refinement()

    print("All specialized agent tests passed!")


if __name__ == "__main__":
    main()
