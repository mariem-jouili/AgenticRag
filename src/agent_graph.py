from langgraph.graph import StateGraph, START, END

from src.agent_state import AgentState, create_initial_state
from src.agent_nodes import AgentNodes
from src.config import MAX_QUERY_REWRITES


class AgentGraph:

    def __init__(self):

        self.nodes = AgentNodes()
        self.graph = self.build_graph()

    # ==============================
    # Local routing
    # ==============================

    def route_after_local(self, state: AgentState):

        if state["context_sufficient"]:
            return "generate_answer"

        if state["rewrite_count"] < MAX_QUERY_REWRITES:
            return "rewrite_query"

        return "search_web"

    # ==============================
    # Combined context routing
    # ==============================

    def route_after_combined(self, state: AgentState):

        if state["context_sufficient"]:
            return "generate_answer"

        return "insufficient_context"

    # ==============================
    # Graph construction
    # ==============================

    def build_graph(self):

        workflow = StateGraph(AgentState)

        # Register nodes
        workflow.add_node(
            "retrieve_local",
            self.nodes.retrieve_local
        )

        workflow.add_node(
            "grade_local",
            self.nodes.grade_local
        )

        workflow.add_node(
            "rewrite_query",
            self.nodes.rewrite_query
        )

        workflow.add_node(
            "search_web",
            self.nodes.search_web
        )

        workflow.add_node(
            "grade_combined",
            self.nodes.grade_combined
        )

        workflow.add_node(
            "generate_answer",
            self.nodes.generate_answer
        )

        workflow.add_node(
            "insufficient_context",
            self.nodes.insufficient_context
        )

        # Entry point
        workflow.add_edge(START, "retrieve_local")

        # Local evaluation
        workflow.add_edge(
            "retrieve_local",
            "grade_local"
        )

        # Conditional routing
        workflow.add_conditional_edges(
            "grade_local",
            self.route_after_local,
            {
                "generate_answer": "generate_answer",
                "rewrite_query": "rewrite_query",
                "search_web": "search_web"
            }
        )

        # Retrieval loop
        workflow.add_edge(
            "rewrite_query",
            "retrieve_local"
        )

        # Web evaluation
        workflow.add_edge(
            "search_web",
            "grade_combined"
        )

        workflow.add_conditional_edges(
            "grade_combined",
            self.route_after_combined,
            {
                "generate_answer": "generate_answer",
                "insufficient_context": "insufficient_context"
            }
        )

        # End points
        workflow.add_edge("generate_answer", END)
        workflow.add_edge("insufficient_context", END)

        # Compile graph
        return workflow.compile()

    # ==============================
    # Execute agent
    # ==============================

    def run(self, question: str):

        initial_state = create_initial_state(question)

        return self.graph.invoke(
            initial_state,
            config={"recursion_limit": 20}
        )