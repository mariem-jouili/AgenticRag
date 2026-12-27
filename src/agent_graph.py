from langgraph.graph import StateGraph, START, END

from src.config import MAX_QUERY_REWRITES

from src.agent_state import (
    AgentState,
    create_initial_state
)

from src.agent_nodes import AgentNodes
from src.answer_reflection import AnswerReflection
from src.conversation_memory import ConversationMemory
from src.source_guardrails import SourceGuardrails

from src.conversation_contextualizer import (
    ConversationContextualizer
)


class AgentGraph:

    def __init__(self):

        self.nodes = AgentNodes()

        self.reflection = AnswerReflection(
            self.nodes
        )

        self.memory = ConversationMemory()

        self.contextualizer = ConversationContextualizer(
            self.nodes
        )

        self.source_guardrails = SourceGuardrails()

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
            "contextualize_question",
            self.contextualizer.contextualize
        )

        workflow.add_node(
            "plan_tools",
            self.nodes.plan_tools
        )

        workflow.add_node(
            "execute_selected_tools",
            self.nodes.execute_selected_tools
        )

        workflow.add_node(
            "screen_sources",
            self.source_guardrails.screen_sources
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
            "contextualize_question"
        )

        workflow.add_edge(
            "contextualize_question",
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

        # Source security screening

        workflow.add_edge(
            "execute_selected_tools",
            "screen_sources"
        )

        # Evaluate accepted sources only

        workflow.add_edge(
            "screen_sources",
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

        # Reflection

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
    # Conversation history
    # ==============================

    def get_history(self, thread_id: str):

        return self.memory.get_history(
            thread_id
        )

    # ==============================
    # Clear conversation memory
    # ==============================

    def clear_memory(self, thread_id: str):

        self.memory.clear(
            thread_id
        )

    # ==============================
    # Execute agent
    # ==============================

    def run(
        self,
        question: str,
        thread_id: str | None = None
    ) -> AgentState:

        initial_state = create_initial_state(
            question
        )

        # Load conversation history

        if thread_id is not None:

            thread_id = self.memory.validate_thread_id(
                thread_id
            )

            initial_state["thread_id"] = thread_id

            initial_state["conversation_history"] = (
                self.memory.get_history(thread_id)
            )

        # Execute LangGraph

        result = self.graph.invoke(
            initial_state,
            config={
                "recursion_limit": 20
            }
        )

        # Save only verified conversation turns

        if thread_id is not None:

            verified = (
                result.get("success") is True
                and result.get("answer_verified") is True
            )

            saved = self.memory.remember(
                thread_id=thread_id,
                question=result["original_question"],
                resolved_question=result["resolved_question"],
                answer=result.get("answer", ""),
                verified=verified
            )

            trace = result.get("trace", []).copy()

            if saved:

                trace.append(
                    "Conversation memory: verified turn saved"
                )

            else:

                trace.append(
                    "Conversation memory: turn not saved"
                )

            result["trace"] = trace

        return result