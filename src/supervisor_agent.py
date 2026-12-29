"""Coordinate the existing planner and authorized retrieval specialists."""

from src.guardrails import InputGuardrails, GuardrailViolation
from src.specialized_agents import (
    DocumentAgent,
    SQLAgent,
    WebAgent,
    SpecialistResult,
)


class SupervisorAgent:

    SPECIALISTS = {
        "document_retrieval": DocumentAgent,
        "sql_retrieval": SQLAgent,
        "web_search": WebAgent,
    }

    DENIED_SCOPES = {
        "out_of_scope",
        "forbidden",
        "classification_error",
    }

    def __init__(
        self,
        planner,
        invoke_tool,
        allowed_tools,
        ask_llm=None,
    ):

        if isinstance(allowed_tools, str):
            raise ValueError(
                "allowed_tools must be a collection of tool names."
            )

        allowed_tools = set(allowed_tools)

        if not allowed_tools or (
            allowed_tools - self.SPECIALISTS.keys()
        ):
            raise ValueError("Invalid allowed_tools.")

        self.planner = planner

        self.agents = {
            tool_name: agent_class(
                invoke_tool,
                ask_llm
            )
            for tool_name, agent_class in self.SPECIALISTS.items()
            if tool_name in allowed_tools
        }

    # ==============================
    # Supervisor planning
    # ==============================

    def plan(self, state):

        trace = state.get("trace", []).copy()

        if state.get("scope_status") in self.DENIED_SCOPES:

            return {
                "selected_tools": [],
                "tool_requests": [],
                "trace": trace + [
                    "Supervisor: planning blocked by scope guardrails"
                ],
            }

        # Reuse the existing LLM planner once.
        # Do not perform a second routing/model call.

        plan = self.planner.plan(state)

        trace = plan.get("trace", trace).copy()

        requests = []
        selected_tools = []

        for request in plan.get("tool_requests", []):

            if not isinstance(request, dict):

                trace.append(
                    "Supervisor: invalid request blocked"
                )

                continue

            name = request.get("tool_name")

            if (
                not isinstance(name, str)
                or name not in self.agents
            ):

                trace.append(
                    "Supervisor: unauthorized agent blocked"
                )

                continue

            if name in selected_tools:

                continue

            try:

                query = InputGuardrails.validate_question(
                    request.get("query")
                )

            except GuardrailViolation as exc:

                trace.append(
                    f"Supervisor: query blocked ({name}: {exc.code})"
                )

                continue

            requests.append({
                "tool_name": name,
                "query": query,
            })

            selected_tools.append(name)

        agents = [
            self.agents[name].name
            for name in selected_tools
        ]

        trace.append(
            f"Supervisor: selected agents {agents}"
        )

        return {
            **plan,
            "selected_tools": selected_tools,
            "tool_requests": requests,
            "trace": trace,
        }

    # ==============================
    # Delegate one authorized task
    # ==============================

    def delegate(self, tool_name, query) -> SpecialistResult:

        if (
            not isinstance(tool_name, str)
            or tool_name not in self.agents
        ):

            raise ValueError("Unauthorized specialist agent.")

        query = InputGuardrails.validate_question(query)

        # Preserve the worker's evidence and trace.
        # Tool errors propagate to the existing AgentNodes handlers.

        return self.agents[tool_name].run(query)
