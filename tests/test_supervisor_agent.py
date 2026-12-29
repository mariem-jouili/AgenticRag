"""Offline tests for the supervisor and restricted dispatch."""

from unittest.mock import Mock

from src.supervisor_agent import SupervisorAgent


ALL_TOOLS = {
    "document_retrieval",
    "sql_retrieval",
    "web_search",
}


def make_plan(*names):
    question = "Explain Random Forest."
    return {
        "selected_tools": list(names),
        "tool_requests": [
            {"tool_name": name, "query": question}
            for name in names
        ],
        "trace": ["Planner executed"],
    }


def test_planning():
    planner = Mock()
    planner.plan.return_value = make_plan(
        "document_retrieval", "web_search"
    )
    invoke = Mock()
    llm = Mock()
    supervisor = SupervisorAgent(planner, invoke, ALL_TOOLS, llm)
    state = {"question": "Explain Random Forest.", "scope_status": "allowed"}

    plan = supervisor.plan(state)

    assert plan["selected_tools"] == [
        "document_retrieval", "web_search"
    ]
    assert "Document Agent" in plan["trace"][-1]
    assert "Web Agent" in plan["trace"][-1]
    planner.plan.assert_called_once_with(state)
    invoke.assert_not_called()
    llm.assert_not_called()
    print("TEST 1 PASSED: Supervisor reuses the planner exactly once.")


def test_delegation():
    planner = Mock()
    invoke = Mock(side_effect=[
        [{"source_type": "document"}],
        {"success": True, "row_count": 1, "rows": [[16]]},
        [{"source_type": "web"}],
    ])
    llm = Mock()
    supervisor = SupervisorAgent(planner, invoke, ALL_TOOLS, llm)

    doc = supervisor.delegate("document_retrieval", "What is Random Forest?")
    sql = supervisor.delegate("sql_retrieval", "How many experiments?")
    web = supervisor.delegate("web_search", "Find machine learning research.")

    assert doc.data == [{"source_type": "document"}]
    assert sql.data["rows"] == [[16]]
    assert web.data == [{"source_type": "web"}]
    assert [c.args[0] for c in invoke.call_args_list] == [
        "document_retrieval", "sql_retrieval", "web_search"
    ]
    llm.assert_not_called()
    planner.plan.assert_not_called()
    print("TEST 2 PASSED: Tasks delegated to all three specialists.")


def test_tool_restrictions():
    planner = Mock()
    planner.plan.return_value = make_plan(
        "document_retrieval", "sql_retrieval", "web_search"
    )
    invoke = Mock()
    supervisor = SupervisorAgent(
        planner, invoke, {"document_retrieval"}
    )
    plan = supervisor.plan({"scope_status": "allowed"})

    assert plan["selected_tools"] == ["document_retrieval"]
    assert len(plan["tool_requests"]) == 1

    try:
        supervisor.delegate("sql_retrieval", "How many experiments?")
    except ValueError:
        pass
    else:
        raise AssertionError("Disabled agent must be blocked.")

    invoke.assert_not_called()

    print("TEST 3 PASSED: Disabled agents rejected during planning and delegation.")


def test_scope():
    planner = Mock()
    invoke = Mock()
    supervisor = SupervisorAgent(planner, invoke, ALL_TOOLS)

    for status in ("forbidden", "out_of_scope", "classification_error"):
        plan = supervisor.plan({"scope_status": status})
        assert plan["tool_requests"] == []
        assert plan["selected_tools"] == []

    planner.plan.assert_not_called()
    invoke.assert_not_called()
    print("TEST 4 PASSED: Denied scope blocked before planning.")


def test_invalid_queries():
    planner = Mock()
    planner.plan.return_value = {
        "selected_tools": ["document_retrieval"],
        "tool_requests": [
            {"tool_name": "document_retrieval", "query": ""},
            {"tool_name": "document_retrieval", "query": "What is Random Forest?"},
            {"tool_name": "document_retrieval", "query": "What is Random Forest?"},
        ],
        "trace": [],
    }
    invoke = Mock()
    supervisor = SupervisorAgent(planner, invoke, ALL_TOOLS)
    plan = supervisor.plan({"scope_status": "allowed"})

    assert len(plan["tool_requests"]) == 1
    assert plan["tool_requests"][0]["query"] == "What is Random Forest?"
    assert any("query blocked" in step for step in plan["trace"])
    invoke.assert_not_called()
    print("TEST 5 PASSED: Invalid and duplicate requests removed.")


def main():
    test_planning()
    test_delegation()
    test_tool_restrictions()
    test_scope()
    test_invalid_queries()
    print("All supervisor agent tests passed!")


if __name__ == "__main__":
    main()
