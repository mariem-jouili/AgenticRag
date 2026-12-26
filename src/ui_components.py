import html
import streamlit as st

from urllib.parse import urlparse

from src.config import (
    APP_NAME,
    APP_VERSION,
    ASSETS_DIR,
    EMBEDDING_DIMENSION
)


# ==============================
# Custom CSS
# ==============================

def load_css():

    css_file = ASSETS_DIR / "style.css"

    if css_file.exists():

        st.markdown(
            f"<style>{css_file.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )


# ==============================
# Application header
# ==============================

def render_header(title, subtitle):

    if not (ASSETS_DIR / "style.css").exists():

        st.title(title)
        st.caption(subtitle)
        return

    st.markdown(
        f"""
        <div class="page-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==============================
# Section header
# ==============================

def render_section(title, description=None):

    st.subheader(title)

    if description:
        st.caption(description)


# ==============================
# Metric card
# ==============================

def render_metric_card(label, value, description=""):

    if not (ASSETS_DIR / "style.css").exists():

        st.metric(
            label=label,
            value=value,
            help=description or None
        )

        return

    st.markdown(
        f"""
        <div class="metric-card">

            <div class="metric-label">
                {html.escape(str(label))}
            </div>

            <div class="metric-value">
                {html.escape(str(value))}
            </div>

            <div class="metric-description">
                {html.escape(str(description))}
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ==============================
# Knowledge base statistics
# ==============================

def render_statistics(stats):

    col1, col2, col3 = st.columns(3)

    with col1:

        render_metric_card(
            "Documents",
            stats["documents"],
            "Technical PDF files"
        )

    with col2:

        render_metric_card(
            "Indexed Chunks",
            stats["chunks"],
            "Stored in ChromaDB"
        )

    with col3:

        render_metric_card(
            "Embedding Dimensions",
            EMBEDDING_DIMENSION,
            "Vector representation"
        )


# ==============================
# Retrieved sources
# ==============================

def render_sources(sources, key_prefix="source"):

    if not sources:

        st.info("No sources available.")
        return

    st.subheader("Retrieved Sources")

    for index, source in enumerate(sources, start=1):

        source_type = source.get(
            "source_type",
            "document"
        )

        title = source.get("source") or "Unknown"

        # ==============================
        # Local PDF source
        # ==============================

        if source_type == "document":

            with st.expander(f"[S{index}] PDF Source"):

                st.text(title)

                st.caption(
                    f"Page: {source.get('page', 'Unknown')}"
                )

                st.text(
                    source.get("content", "")
                )

        # ==============================
        # Web source
        # ==============================

        elif source_type == "web":

            with st.expander(f"[S{index}] Web Source"):

                st.text(title)

                url = source.get("url")

                if url:

                    try:

                        parsed = urlparse(url)

                        if (
                            parsed.scheme in ("http", "https")
                            and parsed.netloc
                        ):

                            st.link_button(
                                "Open Web Source",
                                url,
                                key=f"{key_prefix}_{index}"
                            )

                    except ValueError:

                        st.caption("Invalid source URL.")

                st.text(
                    source.get("content", "")
                )


# ==============================
# Agent statistics
# ==============================

def render_agent_statistics(result):

    st.subheader("Agent Statistics")

    col1, col2, col3 = st.columns(3)

    with col1:

        render_metric_card(
            "Local Results",
            len(result.get("local_results", [])),
            "Retrieved from ChromaDB"
        )

    with col2:

        render_metric_card(
            "Web Results",
            len(result.get("web_results", [])),
            "Retrieved from Tavily"
        )

    with col3:

        render_metric_card(
            "Query Rewrites",
            result.get("rewrite_count", 0),
            "Number of query reformulations"
        )


# ==============================
# Agent execution trace
# ==============================

def render_agent_trace(result):

    st.subheader("Agent Execution Trace")

    trace = result.get("trace", [])

    if not trace:

        st.info("No execution trace available.")
        return

    with st.expander("View Agent Execution Steps"):

        for index, step in enumerate(trace, start=1):

            st.text(f"{index}. {step}")


# ==============================
# Footer
# ==============================

def render_footer():

    if not (ASSETS_DIR / "style.css").exists():

        st.divider()

        st.caption(f"{APP_NAME} · v{APP_VERSION}")

        st.caption(
            "Powered by LangGraph, LangChain, "
            "ChromaDB, Tavily and Gemini"
        )

        st.caption(
            "AI-generated answers. Verify the cited sources."
        )

        return

    st.markdown(
        f"""
        <div class="app-footer">

            <p>
                {html.escape(APP_NAME)}
                · v{html.escape(APP_VERSION)}
            </p>

            <p>
                Powered by LangGraph, LangChain,
                ChromaDB, Tavily and Gemini
            </p>

            <p>
                AI-generated answers.
                Verify the cited sources.
            </p>

        </div>
        """,
        unsafe_allow_html=True
    )