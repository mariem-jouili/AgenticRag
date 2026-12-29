from uuid import uuid4

import streamlit as st

from src.config import (
    APP_NAME,
    APP_VERSION,
    GEMINI_MODEL,
    TOP_K,
    WEB_TOP_K,
    MAX_QUERY_REWRITES,
    MAX_MEMORY_TURNS,
    MAX_QUESTION_LENGTH
)

from src.agent_graph import AgentGraph
from src.sql_service import SQLService

from src.ui_components import (
    load_css,
    render_header,
    render_section,
    render_statistics,
    render_database_statistics,
    render_sources,
    render_cited_sources,
    render_agent_tools,
    render_agent_statistics,
    render_agent_trace,
    render_memory_information,
    render_answer_status,
    render_tool_errors,
)


# ==============================
# Execution modes
# ==============================

EXECUTION_MODES = {
    "Agentic RAG": {
        "use_mcp": False,
        "multi_agent": False,
    },
    "Agentic RAG + MCP": {
        "use_mcp": True,
        "multi_agent": False,
    },
    "Multi-Agent": {
        "use_mcp": False,
        "multi_agent": True,
    },
    "Multi-Agent + MCP": {
        "use_mcp": True,
        "multi_agent": True,
    },
}


# ==============================
# Page configuration
# ==============================

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/hub:",
    layout="centered",
    initial_sidebar_state="expanded"
)


# ==============================
# Database statistics
# ==============================

def get_database_statistics():

    sql_service = SQLService()

    statistics = {}

    for table in ("datasets", "models", "experiments"):

        result = sql_service.execute_query(
            f"SELECT COUNT(*) AS total FROM {table}"
        )

        statistics[table] = result["rows"][0][0]

    return statistics


# ==============================
# Initialize application
# ==============================

def initialize_application(mode):

    # Each Streamlit session owns its graph.
    # Changing mode creates a separate conversation.

    previous_mode = st.session_state.get("active_execution_mode")

    needs_agent = (
        "agent" not in st.session_state
        or previous_mode != mode
    )

    if needs_agent:

        with st.spinner("Initializing AgenticRAG..."):

            try:

                agent = AgentGraph()

                # Configure only this graph's nodes.
                # Do not modify global environment variables.

                agent.nodes.configure_execution_mode(
                    **EXECUTION_MODES[mode]
                )

                statistics = (
                    agent.nodes.tools.rag_service
                    .get_statistics()
                )

                # Commit the new session only after successful initialization.

                st.session_state["agent"] = agent
                st.session_state["active_execution_mode"] = mode
                st.session_state["knowledge_stats"] = statistics

                if previous_mode != mode:

                    st.session_state["thread_id"] = uuid4().hex
                    st.session_state["messages"] = []

            except Exception as exc:

                st.error(
                    "Unable to initialize AgenticRAG."
                )

                st.caption(
                    f"Error type: {type(exc).__name__}"
                )

                st.stop()

    # Initialize SQL statistics

    if "database_stats" not in st.session_state:

        try:

            st.session_state["database_stats"] = (
                get_database_statistics()
            )

        except Exception:

            st.session_state["database_stats"] = None

    # Initialize conversation identifier

    if "thread_id" not in st.session_state:

        st.session_state["thread_id"] = (
            uuid4().hex
        )

    # Initialize chat history

    if "messages" not in st.session_state:

        st.session_state["messages"] = []


# ==============================
# Reset conversation
# ==============================

def reset_conversation(agent):

    current_thread = st.session_state["thread_id"]

    try:

        agent.clear_memory(
            current_thread
        )

    except Exception:

        st.error(
            "Unable to clear the conversation memory."
        )

        return

    # Generate a new conversation identifier

    st.session_state["thread_id"] = (
        uuid4().hex
    )

    # Clear displayed messages

    st.session_state["messages"] = []

    st.rerun()


# ==============================
# Choose execution mode
# ==============================

def render_execution_mode():

    with st.sidebar:

        st.subheader(":material/hub: AgenticRAG", anchor=False)

        mode = st.selectbox(
            "Execution mode",
            options=list(EXECUTION_MODES),
            key="execution_mode",
            help="Changing mode starts a new conversation."
        )

        st.caption("Changing mode starts a new conversation.")

        if EXECUTION_MODES[mode]["use_mcp"]:

            with st.expander("MCP server", icon=":material/dns:"):

                st.caption(
                    "Start the local server in a separate terminal:"
                )

                st.code(
                    "python -m src.mcp_server --http",
                    language="powershell"
                )

        if EXECUTION_MODES[mode]["multi_agent"]:

            with st.expander("Specialized agents", icon=":material/groups:"):

                st.write("Supervisor Agent")
                st.write("Document Agent")
                st.write("SQL Agent")
                st.write("Web Agent")

    return mode


# ==============================
# Render sidebar
# ==============================

def render_sidebar(agent):

    with st.sidebar:

        if st.button(
            "New conversation", icon=":material/add:", type="primary", width="stretch"
        ):
            reset_conversation(agent)

        history = agent.get_history(st.session_state["thread_id"])
        st.caption(f"Verified memory turns: {len(history)} / {MAX_MEMORY_TURNS}")
        show_details = st.toggle("Show agent details", value=True)

        st.divider()
        st.caption("KNOWLEDGE SOURCES")
        st.markdown(
            ":material/description: Technical PDFs  \n"
            ":material/database: Experiment database  \n"
            ":material/language: Web search"
        )
        with st.expander("Configuration", icon=":material/tune:"):
            st.caption("Generation model")
            st.text(GEMINI_MODEL)
            st.write(f"Local results: {TOP_K}")
            st.write(f"Web results: {WEB_TOP_K}")
            st.write(f"Max query rewrites: {MAX_QUERY_REWRITES}")

        with st.expander("Technology stack", icon=":material/layers:"):
            st.write("LangGraph, LangChain, MCP, ChromaDB, SQLite, Tavily, "
                     "Google Gemini, Hugging Face and Streamlit")

        st.caption(f"Version {APP_VERSION}")

    return show_details


# ==============================
# Render knowledge bases
# ==============================

def render_knowledge_bases():

    render_section("Document Knowledge Base")

    render_statistics(
        st.session_state["knowledge_stats"]
    )

    database_stats = st.session_state.get(
        "database_stats"
    )

    if database_stats is not None:

        render_database_statistics(
            database_stats
        )

    else:

        st.warning(
            "SQL knowledge base statistics unavailable."
        )


# ==============================
# Render assistant result
# ==============================

def render_assistant_result(
    result,
    key_prefix,
    show_details=True
):

    # Display answer status

    render_answer_status(result)

    success = result.get("success") is True

    verified = result.get(
        "answer_verified"
    ) is True

    has_citations = (
        result.get("citation_count", 0) > 0
    )

    # Display only verified and cited answers

    if success and verified and has_citations:

        st.markdown(
            result.get("answer", ""),
            unsafe_allow_html=False
        )

    elif success:

        st.warning(
            "The answer could not be displayed "
            "because its verification is incomplete."
        )

    else:

        st.text(
            result.get(
                "answer",
                "Unable to complete the request."
            )
        )

    # Display conversation context if memory was used

    render_memory_information(result)

    # Verified response details

    if success and verified and has_citations:

        if show_details:

            cited_tab, retrieved_tab, details_tab = st.tabs([
                "Cited Sources",
                "Retrieved Sources",
                "Agent Details"
            ])

            # Actually cited sources

            with cited_tab:

                render_cited_sources(
                    result,
                    key_prefix=f"{key_prefix}_cited"
                )

            # Available evidence used by the agent

            with retrieved_tab:

                render_sources(
                    result.get("sources", []),
                    key_prefix=f"{key_prefix}_retrieved"
                )

            # Tool usage and execution trace

            with details_tab:

                render_agent_tools(result)

                render_agent_statistics(result)

                render_tool_errors(result)

                render_agent_trace(result)

        else:

            render_cited_sources(
                result,
                key_prefix=f"{key_prefix}_cited"
            )

    # Failed execution details

    elif show_details:

        render_agent_tools(result)

        render_agent_statistics(result)

        render_tool_errors(result)

        render_agent_trace(result)


# ==============================
# Render conversation history
# ==============================

def render_chat_history(show_details):

    for index, message in enumerate(
        st.session_state["messages"]
    ):

        role = message.get("role")

        if role == "user":

            with st.chat_message("user"):

                st.text(
                    message.get("content", "")
                )

        elif role == "assistant":

            with st.chat_message("assistant"):

                result = message.get("result")

                if result is not None:

                    render_assistant_result(
                        result,
                        key_prefix=f"message_{index}",
                        show_details=show_details
                    )

                else:

                    st.text(
                        message.get("content", "")
                    )


# ==============================
# Process user question
# ==============================

def process_question(agent, question):

    question = question.strip()

    if not question:

        st.warning(
            "Please enter a valid question."
        )

        return

    # Store user message

    st.session_state["messages"].append({
        "role": "user",
        "content": question
    })

    # Display user message

    with st.chat_message("user"):

        st.text(question)

    # Execute agent

    with st.chat_message("assistant"):

        with st.spinner(
            "Agent is retrieving, evaluating "
            "and verifying information..."
        ):

            try:

                result = agent.run(
                    question,
                    thread_id=st.session_state["thread_id"]
                )

            except Exception:

                result = agent.failure_result(
                    code="UI_EXECUTION_ERROR",
                    message=(
                        "An unexpected error occurred. "
                        "Please try again."
                    )
                )

    # Store assistant response and its metadata

    st.session_state["messages"].append({
        "role": "assistant",
        "content": result.get("answer", ""),
        "result": result
    })

    # Refresh chat history and sidebar

    st.rerun()


# ==============================
# Main application
# ==============================

def main():

    # Load custom CSS

    load_css()

    # Application header

    render_header(
        APP_NAME,
        "Search technical documents, compare experiments and explore the web."
    )

    # Read the sidebar selection before creating the graph.

    mode = render_execution_mode()

    # Initialize the session for the selected execution mode.

    initialize_application(mode)

    agent = st.session_state["agent"]

    # Render sidebar

    show_details = render_sidebar(agent)

    with st.expander("Knowledge base statistics", icon=":material/monitoring:"):
        render_knowledge_bases()

    starter = None
    if not st.session_state["messages"]:
        st.subheader("What would you like to explore?", anchor=False)
        st.caption("Choose a question or write your own below.")
        examples = (
            ("description", "How do the documents explain overfitting?"),
            ("database", "Which models were tested in the demo experiments?"),
            ("language", "Find recent research on retrieval-augmented generation."),
        )
        for icon, prompt in examples:
            if st.button(prompt, icon=f":material/{icon}:", width="stretch"):
                starter = prompt
        st.caption("Demo experiments are simulated.")

    # Display previous messages

    render_chat_history(
        show_details
    )

    # User question input

    question = st.chat_input(
        "Ask a question about Data Science and AI...",
        max_chars=MAX_QUESTION_LENGTH,
        key="agent_question"
    )

    question = question or starter
    if question is not None:

        process_question(
            agent,
            question
        )

    # Application footer

    st.caption("AI-generated answers may contain errors. Check the cited sources.")


if __name__ == "__main__":

    main()
