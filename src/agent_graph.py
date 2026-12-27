from langgraph.graph import StateGraph, START, END

from src.config import MAX_QUERY_REWRITES

from src.agent_state import (
    AgentState,
    create_initial_state
)

from src.agent_nodes import AgentNodes
from src.answer_reflection import AnswerReflection


class AgentGraph:

    def __init__(self):

        self.nodes = AgentNodes()

        self.reflection = AnswerReflection(
            self.nodes
        )

        self.graph = self.build_graph()

    # ==============================
    # Routing after planning
    # ==============================

    @staticmethod
    def route_after_planning(state: AgentState):

        if state.get("tool_requests"):
            return "execute_selected_tools"

        return "insufficient_context"

    # ==============================
    # Routing after context grading
    # ==============================

    @staticmethod
    def route_after_grading(state: AgentState):

        if state.get("context_sufficient"):
            return "generate_answer"

        if state.get("rewrite_count", 0) < MAX_QUERY_REWRITES:
            return "rewrite_query"

        return "insufficient_context"

    # ==============================
    # Build LangGraph workflow
    # ==============================

    def build_graph(self):

        workflow = StateGraph(AgentState)

        # Register nodes

        workflow.add_node(
            "plan_tools",
            self.nodes.plan_tools
        )

        workflow.add_node(
            "execute_selected_tools",
            self.nodes.execute_selected_tools
        )

        workflow.add_node(
            "grade_combined",
            self.nodes.grade_combined
        )

        workflow.add_node(
            "rewrite_query",
            self.nodes.rewrite_query
        )

        workflow.add_node(
            "generate_answer",
            self.nodes.generate_answer
        )

        workflow.add_node(
            "reflect_answer",
            self.reflection.reflect
        )

        workflow.add_node(
            "insufficient_context",
            self.nodes.insufficient_context
        )

        # Entry point

        workflow.add_edge(
            START,
            "plan_tools"
        )

        # Dynamic tool selection

        workflow.add_conditional_edges(
            "plan_tools",
            self.route_after_planning,
            {
                "execute_selected_tools":
                    "execute_selected_tools",

                "insufficient_context":
                    "insufficient_context"
            }
        )

        # Context evaluation

        workflow.add_edge(
            "execute_selected_tools",
            "grade_combined"
        )

        # Context grading routing

        workflow.add_conditional_edges(
            "grade_combined",
            self.route_after_grading,
            {
                "generate_answer":
                    "generate_answer",

                "rewrite_query":
                    "rewrite_query",

                "insufficient_context":
                    "insufficient_context"
            }
        )

        # Query reformulation loop

        workflow.add_edge(
            "rewrite_query",
            "plan_tools"
        )

        # Answer verification and correction

        workflow.add_edge(
            "generate_answer",
            "reflect_answer"
        )

        # Terminal nodes

        workflow.add_edge(
            "reflect_answer",
            END
        )

        workflow.add_edge(
            "insufficient_context",
            END
        )

        return workflow.compile()

    # ==============================
    # Execute agent
    # ==============================

    def run(self, question: str) -> AgentState:

        initial_state = create_initial_state(
            question
        )

        return self.graph.invoke(
            initial_state,
            config={
                "recursion_limit": 20
            }
        )