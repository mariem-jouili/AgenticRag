import streamlit as st

from src.config import (
    APP_NAME,
    APP_DESCRIPTION,
    APP_VERSION,
    GEMINI_MODEL,
    TOP_K,
    WEB_TOP_K,
    MAX_QUERY_REWRITES
)

from src.agent_graph import AgentGraph

from src.ui_components import (
    load_css,
    render_header,
    render_section,
    render_statistics,
    render_sources,
    render_agent_statistics,
    render_agent_trace,
    render_footer
)


# ==============================
# Page configuration
# ==============================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==============================
# Load CSS and header
# ==============================

load_css()

render_header(
    APP_NAME,
    APP_DESCRIPTION
)


# ==============================
# Initialize agent
# ==============================

if "agent" not in st.session_state:

    with st.spinner("Initializing AgenticRAG..."):

        try:

            agent = AgentGraph()

            stats = (
                agent.nodes.tools.rag_service
                .get_statistics()
            )

            st.session_state["agent"] = agent
            st.session_state["knowledge_stats"] = stats

        except Exception as exc:

            st.error("Unable to initialize AgenticRAG.")
            st.caption(f"Error type: {type(exc).__name__}")
            st.stop()


agent = st.session_state["agent"]


# ==============================
# Initialize session state
# ==============================

if "last_result" not in st.session_state:

    st.session_state["last_result"] = None


# ==============================
# Sidebar
# ==============================

with st.sidebar:

    st.header("Configuration")

    st.caption("Generation model")
    st.text(GEMINI_MODEL)

    st.metric("Local Top K", TOP_K)

    st.metric("Web Top K", WEB_TOP_K)

    st.metric(
        "Max Query Rewrites",
        MAX_QUERY_REWRITES
    )

    st.divider()

    st.subheader("Technology Stack")

    st.markdown("""
    - LangGraph
    - LangChain
    - ChromaDB
    - Tavily
    - Google Gemini
    - Hugging Face
    """)

    st.caption(f"Version {APP_VERSION}")

    if st.button("Clear Result"):

        st.session_state["last_result"] = None
        st.rerun()


# ==============================
# Knowledge base
# ==============================

render_section("Knowledge Base")

render_statistics(
    st.session_state["knowledge_stats"]
)

st.divider()


# ==============================
# Question form
# ==============================

render_section(
    "Ask AgenticRAG",
    "Ask questions about Data Science and AI."
)

with st.form("question_form"):

    question = st.text_area(
        "Your question",
        placeholder="What is overfitting in machine learning?",
        height=100
    )

    submitted = st.form_submit_button(
        "Ask Agent",
        type="primary"
    )


# ==============================
# Execute Agentic RAG
# ==============================

if submitted:

    if not question.strip():

        st.warning("Please enter a valid question.")

    else:

        st.session_state["last_result"] = None

        with st.spinner(
            "Agent is searching and evaluating sources..."
        ):

            try:

                result = agent.run(
                    question.strip()
                )

                st.session_state["last_result"] = result

            except Exception as exc:

                st.error(
                    "An error occurred while processing "
                    "your question. Please try again."
                )

                st.caption(
                    f"Error type: {type(exc).__name__}"
                )


# ==============================
# Display results
# ==============================

result = st.session_state["last_result"]

if result is not None:

    st.divider()

    st.subheader("Question")
    st.text(result["question"])

    st.subheader("Agent Response")

    if result["success"]:

        st.success("Answer generated successfully.")

        st.markdown(
            result["answer"],
            unsafe_allow_html=False
        )

    else:

        st.warning(result["answer"])

    st.divider()

    render_agent_statistics(result)

    render_agent_trace(result)

    render_sources(
        result.get("sources", [])
    )


# ==============================
# Footer
# ==============================

render_footer()