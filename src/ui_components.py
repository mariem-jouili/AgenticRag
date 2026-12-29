import html
import json
import re

from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from src.config import (
    APP_NAME,
    APP_VERSION,
    ASSETS_DIR,
    EMBEDDING_DIMENSION
)


# ==============================
# Tool display names
# ==============================

TOOL_LABELS = {
    "document_retrieval": "PDF Document Retrieval",
    "sql_retrieval": "SQL Database Retrieval",
    "web_search": "Web Search"
}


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

            <h1>{html.escape(str(title))}</h1>

            <p>{html.escape(str(subtitle))}</p>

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
            stats.get("documents", 0),
            "Technical PDF files"
        )

    with col2:

        render_metric_card(
            "Indexed Chunks",
            stats.get("chunks", 0),
            "Stored in ChromaDB"
        )

    with col3:

        render_metric_card(
            "Embedding Dimensions",
            EMBEDDING_DIMENSION,
            "Vector representation"
        )


# ==============================
# SQL database statistics
# ==============================

def render_database_statistics(stats):

    st.subheader("SQL Knowledge Base")

    col1, col2, col3 = st.columns(3)

    with col1:

        render_metric_card(
            "Datasets",
            stats.get("datasets", 0)
        )

    with col2:

        render_metric_card(
            "Models",
            stats.get("models", 0)
        )

    with col3:

        render_metric_card(
            "Experiments",
            stats.get("experiments", 0)
        )

    st.caption(
        "The seeded demo experiments are simulated."
    )


# ==============================
# URL validation
# ==============================

def is_valid_url(url):

    if not isinstance(url, str):

        return False

    if not url or any(
        character.isspace()
        or ord(character) < 32
        or ord(character) == 127
        for character in url
    ):

        return False

    try:

        parsed = urlparse(url)

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
        )

    except ValueError:

        return False


# ==============================
# PDF source
# ==============================

def render_document_source(source):

    title = source.get("source") or "Unknown document"

    page = source.get("page")

    st.text(title)

    st.caption(
        f"Page: {page if page is not None else 'Unknown'}"
    )

    st.caption("Retrieved content")

    st.text(
        source.get("content", "")
    )


# ==============================
# Unique SQL column names
# ==============================

def make_unique_columns(columns):

    unique_columns = []

    used_names = set()

    for column in columns:

        base_name = str(column)

        name = base_name

        suffix = 2

        while name in used_names:

            name = f"{base_name}_{suffix}"

            suffix += 1

        used_names.add(name)

        unique_columns.append(name)

    return unique_columns


# ==============================
# SQL source
# ==============================

def render_sql_source(source):

    title = source.get("source") or "Internal database"

    st.text(title)

    try:

        content = json.loads(
            source.get("content", "")
        )

    except (TypeError, ValueError):

        st.warning("Invalid SQL source format.")

        st.text(
            source.get("content", "")
        )

        return

    if not isinstance(content, dict):

        st.warning("Invalid SQL source structure.")

        return

    query = content.get("sql_query")

    # Display SQL query

    if query:

        st.caption("Executed SQL Query")

        st.code(
            str(query),
            language="sql"
        )

    columns = content.get("columns", [])

    rows = content.get("rows", [])

    if not isinstance(columns, list) or not isinstance(rows, list):

        st.warning("Invalid SQL result structure.")

        return

    row_count = content.get(
        "row_count",
        len(rows)
    )

    truncated = content.get(
        "truncated",
        False
    )

    # Display structured results

    st.caption("SQL Results")

    if not rows:

        st.info("No rows returned.")

    elif columns and all(
        isinstance(row, list)
        and len(row) == len(columns)
        for row in rows
    ):

        try:

            dataframe = pd.DataFrame(
                rows,
                columns=make_unique_columns(columns)
            )

            st.dataframe(
                dataframe,
                hide_index=True,
                width="stretch"
            )

        except Exception:

            st.warning(
                "Table display unavailable. Showing raw results."
            )

            st.text(
                json.dumps(
                    rows,
                    ensure_ascii=False,
                    indent=2
                )
            )

    else:

        st.warning("Unexpected SQL result structure.")

        st.text(
            json.dumps(
                rows,
                ensure_ascii=False,
                indent=2
            )
        )

    st.text(f"Returned rows: {row_count}")

    if truncated:

        st.warning(
            "Results were limited by the maximum SQL row count."
        )

    # Display data origin notice

    note = content.get("note")

    if note:

        st.caption("Data Origin")

        st.text(str(note))


# ==============================
# Web source
# ==============================

def render_web_source(source, key_prefix):

    title = source.get("source") or "Unknown web source"

    st.text(title)

    url = source.get("url")

    if is_valid_url(url):

        st.link_button(
            "Open Web Source",
            url,
            key=f"{key_prefix}_link"
        )

    elif url:

        st.warning("Invalid source URL.")

    st.caption("Retrieved content")

    st.text(
        source.get("content", "")
    )


# ==============================
# Retrieved and cited sources
# ==============================

def render_sources(
    sources,
    key_prefix="source",
    heading="Retrieved Sources",
    require_citation_ids=False
):

    st.subheader(heading)

    if not sources:

        st.info("No sources available.")

        return

    for index, source in enumerate(sources, start=1):

        source_type = source.get(
            "source_type",
            "document"
        )

        # Preserve original citation identifiers

        citation_id = source.get("citation_id")

        if not (
            isinstance(citation_id, str)
            and re.fullmatch(r"S[1-9]\d*", citation_id)
        ):

            if require_citation_ids:

                st.warning(
                    "A source has an invalid citation identifier."
                )

                continue

            citation_id = f"S{index}"

        # Local document

        if source_type == "document":

            with st.expander(
                f"[{citation_id}] PDF Source"
            ):

                render_document_source(source)

        # SQL database

        elif source_type == "sql":

            with st.expander(
                f"[{citation_id}] SQL Source"
            ):

                render_sql_source(source)

        # Web search

        elif source_type == "web":

            with st.expander(
                f"[{citation_id}] Web Source"
            ):

                render_web_source(
                    source,
                    key_prefix=f"{key_prefix}_{index}"
                )

        else:

            st.warning("Unsupported source type.")


# ==============================
# Verified cited sources
# ==============================

def render_cited_sources(
    result,
    key_prefix="citation"
):

    if (
        result.get("success") is not True
        or result.get("answer_verified") is not True
    ):

        return

    cited_sources = result.get(
        "cited_sources",
        []
    )

    if not cited_sources:

        st.warning(
            "No verified citations available."
        )

        return

    render_sources(
        cited_sources,
        key_prefix=key_prefix,
        heading="Cited Sources",
        require_citation_ids=True
    )


# ==============================
# Selected and used tools
# ==============================

def render_agent_tools(result):

    st.subheader("Agent Tools")

    selected_tools = result.get(
        "selected_tools",
        []
    )

    used_tools = result.get(
        "used_tools",
        []
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Selected Tools — Last Plan**")

        if selected_tools:

            for tool in selected_tools:

                st.text(
                    TOOL_LABELS.get(tool, tool)
                )

        else:

            st.caption("No tools selected.")

    with col2:

        st.markdown("**Attempted Tools**")

        if used_tools:

            for tool in used_tools:

                st.text(
                    TOOL_LABELS.get(tool, tool)
                )

        else:

            st.caption("No tools executed.")


# ==============================
# Agent statistics
# ==============================

def render_agent_statistics(result):

    st.subheader("Agent Statistics")

    # Retrieval statistics

    col1, col2, col3 = st.columns(3)

    with col1:

        render_metric_card(
            "Local Results",
            len(result.get("local_results", [])),
            "Retrieved from ChromaDB"
        )

    with col2:

        render_metric_card(
            "SQL Results",
            len(result.get("sql_results", [])),
            "Structured database sources"
        )

    with col3:

        render_metric_card(
            "Web Results",
            len(result.get("web_results", [])),
            "Retrieved from Tavily"
        )

    # Agent reasoning statistics

    col4, col5, col6 = st.columns(3)

    with col4:

        render_metric_card(
            "SQL Rows",
            result.get("sql_row_count", 0),
            "Database rows returned"
        )

    with col5:

        render_metric_card(
            "Query Rewrites",
            result.get("rewrite_count", 0),
            "Number of query reformulations"
        )

    with col6:

        render_metric_card(
            "Answer Revisions",
            result.get("reflection_count", 0),
            "Reflection-based answer corrections"
        )

    # Citation and security statistics

    col7, col8, col9 = st.columns(3)

    with col7:

        render_metric_card(
            "Cited Sources",
            result.get("citation_count", 0),
            "Sources cited in the verified answer"
        )

    with col8:

        render_metric_card(
            "Blocked Sources",
            result.get("blocked_sources", 0),
            "Sources rejected by security checks"
        )

    with col9:

        render_metric_card(
            "Tool Attempts",
            len(result.get("used_tools", [])),
            "Tools recorded by the agent"
        )


# ==============================
# Conversation memory information
# ==============================

def render_memory_information(result):

    if not result.get("memory_used"):

        return

    with st.expander("Conversation Context"):

        st.success("Conversation memory used.")

        st.caption("Original Question")

        st.text(
            result.get("original_question", "")
        )

        st.caption("Resolved Question")

        st.text(
            result.get("resolved_question", "")
        )


# ==============================
# Answer verification status
# ==============================

def render_answer_status(result):

    success = result.get("success")

    verified = result.get("answer_verified")

    if success is True and verified is True:

        st.success("Answer generated and verified successfully.")

    elif success is True:

        st.warning("Answer generated but not verified.")

    else:

        st.warning("The agent could not complete the request.")

        error = result.get("error")

        if error:

            st.caption("Error Code")

            st.text(str(error))


# ==============================
# Tool errors
# ==============================

def render_tool_errors(result):

    tool_errors = result.get(
        "tool_errors",
        []
    )

    if not tool_errors:

        return

    with st.expander("Tool Execution Warnings"):

        for error in tool_errors:

            st.text(str(error))


# ==============================
# Agent execution trace
# ==============================

def render_agent_trace(result):

    st.subheader("Agent Execution Trace")

    trace = result.get(
        "trace",
        []
    )

    if not trace:

        st.info("No execution trace available.")

        return

    with st.expander("View Agent Execution Steps"):

        for index, step in enumerate(trace, start=1):

            st.text(
                f"{index}. {step}"
            )


# ==============================
# Footer
# ==============================

def render_footer():

    if not (ASSETS_DIR / "style.css").exists():

        st.divider()

        st.caption(
            f"{APP_NAME} · v{APP_VERSION}"
        )

        st.caption(
            "Powered by LangGraph, LangChain, ChromaDB, "
            "SQLite, Tavily and Gemini"
        )

        st.caption(
            "AI-generated answers. Verify the cited sources."
        )

        return

    st.markdown(
        f"""
        <div class="app-footer">

            <p>
                {html.escape(str(APP_NAME))}
                · v{html.escape(str(APP_VERSION))}
            </p>

            <p>
                Powered by LangGraph, LangChain,
                ChromaDB, SQLite, Tavily and Gemini
            </p>

            <p>
                AI-generated answers.
                Verify the cited sources.
            </p>

        </div>
        """,
        unsafe_allow_html=True
    )