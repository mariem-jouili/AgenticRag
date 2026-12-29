from copy import deepcopy

from langgraph.graph import StateGraph, START, END
from langgraph.errors import GraphRecursionError

from src.config import (
    MAX_QUERY_REWRITES,
    MAX_GRAPH_STEPS
)

from src.api_clients import is_rate_limit_error
from src.guardrails import GuardrailViolation

from src.agent_state import (
    AgentState,
    create_initial_state
)

from src.agent_nodes import AgentNodes
from src.answer_reflection import AnswerReflection
from src.conversation_memory import ConversationMemory
from src.source_guardrails import SourceGuardrails
from src.scope_guardrails import ScopeGuardrails
from src.citation_manager import CitationManager

from src.conversation_contextualizer import (
    ConversationContextualizer
)


class AgentGraph:

    def __init__(self, allowed_tools=None):

        self.nodes = AgentNodes(
            allowed_tools=allowed_tools
        )

        self.reflection = AnswerReflection(
            self.nodes
        )

        self.memory = ConversationMemory()

        self.contextualizer = ConversationContextualizer(
            self.nodes
        )

        self.source_guardrails = SourceGuardrails()

        self.scope_guardrails = ScopeGuardrails(
            self.nodes
        )

        self.graph = self.build_graph()
    # ==============================
    # Routing after scope validation
    # ==============================

    @staticmethod
    def route_after_scope(state: AgentState):

        if state.get("scope_status") == "allowed":

            return "plan_tools"

        return "reject_question"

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

        citation_manager = CitationManager()

        # Register nodes

        workflow.add_node(
            "contextualize_question",
            self.contextualizer.contextualize
        )

        workflow.add_node(
            "check_scope",
            self.scope_guardrails.check_scope
        )

        workflow.add_node(
            "reject_question",
            self.scope_guardrails.reject_question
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
            "finalize_citations",
            citation_manager.finalize_citations
        )

        workflow.add_node(
            "insufficient_context",
            self.nodes.insufficient_context
        )

        # ==============================
        # Entry point
        # ==============================

        workflow.add_edge(
            START,
            "contextualize_question"
        )

        # ==============================
        # Scope validation
        # ==============================

        workflow.add_edge(
            "contextualize_question",
            "check_scope"
        )

        workflow.add_conditional_edges(
            "check_scope",
            self.route_after_scope,
            {
                "plan_tools": "plan_tools",
                "reject_question": "reject_question"
            }
        )

        # ==============================
        # Dynamic tool selection
        # ==============================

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

        # ==============================
        # Source security screening
        # ==============================

        workflow.add_edge(
            "execute_selected_tools",
            "screen_sources"
        )

        # ==============================
        # Context evaluation
        # ==============================

        workflow.add_edge(
            "screen_sources",
            "grade_combined"
        )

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

        # ==============================
        # Query reformulation loop
        # ==============================

        workflow.add_edge(
            "rewrite_query",
            "plan_tools"
        )

        # ==============================
        # Answer reflection
        # ==============================

        workflow.add_edge(
            "generate_answer",
            "reflect_answer"
        )

        # ==============================
        # Citation finalization
        # ==============================

        workflow.add_edge(
            "reflect_answer",
            "finalize_citations"
        )

        # ==============================
        # Terminal nodes
        # ==============================

        workflow.add_edge(
            "finalize_citations",
            END
        )

        workflow.add_edge(
            "insufficient_context",
            END
        )

        workflow.add_edge(
            "reject_question",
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
    # Controlled failure result
    # ==============================

    @staticmethod
    def failure_result(
        code: str,
        message: str,
        state: AgentState | None = None
    ) -> AgentState:

        if state is None:

            state = create_initial_state(
                "Invalid request"
            )

            state.update({
                "question": "",
                "query": "",
                "original_question": "",
                "resolved_question": ""
            })

        return {
            **state,

            # Final response

            "answer": message,
            "success": False,
            "error": code,

            # Verification status

            "context_sufficient": False,
            "answer_verified": None,

            # Discard potentially unscreened sources

            "local_results": [],
            "sql_results": [],
            "web_results": [],
            "sources": [],

            # Discard unverified citations

            "cited_sources": [],
            "citation_count": 0,

            # Preserve previous execution steps

            "trace": state.get("trace", []) + [
                f"Execution stopped: {code}"
            ]
        }

    # ==============================
    # Execute agent safely
    # ==============================

    def run(
        self,
        question: str,
        thread_id: str | None = None
    ) -> AgentState:

        # ==============================
        # Validate user input
        # ==============================

        try:

            initial_state = create_initial_state(
                question
            )

        except GuardrailViolation as error:

            return self.failure_result(
                code=error.code,
                message=str(error)
            )

        # ==============================
        # Load conversation history
        # ==============================

        if thread_id is not None:

            try:

                thread_id = self.memory.validate_thread_id(
                    thread_id
                )

                initial_state["thread_id"] = thread_id

                initial_state["conversation_history"] = (
                    self.memory.get_history(thread_id)
                )

            except ValueError:

                return self.failure_result(
                    code="INVALID_THREAD_ID",
                    message="Invalid conversation identifier.",
                    state=initial_state
                )

        # ==============================
        # Initialize execution tracking
        # ==============================

        last_state = deepcopy(initial_state)

        received_state = False

        # ==============================
        # Execute LangGraph with streaming
        # ==============================

        try:

            for event in self.graph.stream(

                initial_state,

                config={
                    "recursion_limit": MAX_GRAPH_STEPS
                },

                stream_mode="values",

                version="v2"

            ):

                if event["type"] == "values":

                    last_state = deepcopy(
                        event["data"]
                    )

                    received_state = True

            if not received_state:

                raise RuntimeError(
                    "Graph returned no state."
                )

            result = last_state

        # ==============================
        # Graph recursion limit
        # ==============================

        except GraphRecursionError:

            return self.failure_result(
                code="GRAPH_RECURSION_LIMIT",
                message=(
                    "The agent reached its maximum execution "
                    "steps. Please simplify your question."
                ),
                state=last_state
            )

        # ==============================
        # Timeout error
        # ==============================

        except TimeoutError:

            return self.failure_result(
                code="REQUEST_TIMEOUT",
                message=(
                    "The request took too long. "
                    "Please try again."
                ),
                state=last_state
            )

        # ==============================
        # Connection error
        # ==============================

        except ConnectionError:

            return self.failure_result(
                code="CONNECTION_ERROR",
                message=(
                    "A service is currently unavailable. "
                    "Please try again."
                ),
                state=last_state
            )

        # ==============================
        # API rate limit and other errors
        # ==============================

        except Exception as error:

            last_state["trace"] = (
                last_state.get("trace", []) + [
                    f"Agent execution error: "
                    f"{type(error).__name__}"
                ]
            )

            # Detect API rate limits

            if is_rate_limit_error(error):

                return self.failure_result(
                    code="API_RATE_LIMIT",
                    message=(
                        "The AI service rate limit has been "
                        "reached. Please try again later."
                    ),
                    state=last_state
                )

            # Handle unexpected errors

            return self.failure_result(
                code="AGENT_EXECUTION_ERROR",
                message=(
                    "An unexpected error occurred while "
                    "processing your question."
                ),
                state=last_state
            )

        # ==============================
        # Save verified conversation turns
        # ==============================

        if thread_id is not None:

            verified = (
                result.get("success") is True
                and result.get("answer_verified") is True
                and result.get("citation_count", 0) > 0
            )

            trace = result.get("trace", []).copy()

            try:

                saved = self.memory.remember(

                    thread_id=thread_id,

                    question=result["original_question"],

                    resolved_question=result["resolved_question"],

                    answer=result.get("answer", ""),

                    verified=verified

                )

                if saved:

                    trace.append(
                        "Conversation memory: verified turn saved"
                    )

                else:

                    trace.append(
                        "Conversation memory: turn not saved"
                    )

            except Exception as error:

                trace.append(
                    f"Conversation memory error: "
                    f"{type(error).__name__}"
                )

            result["trace"] = trace

        return result