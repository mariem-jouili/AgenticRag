import argparse
import csv
import json
import os

from datetime import datetime, timezone
from uuid import uuid4

from src.config import (
    BASE_DIR,
    GEMINI_MODEL,
    TOP_K
)

from src.agent_graph import AgentGraph

from src.evaluation_metrics import measure_execution


# ==============================
# Evaluation paths
# ==============================

EVALUATION_DIR = (
    BASE_DIR
    / "data"
    / "evaluation"
    / "agentic_comparison"
)

QUESTIONS_FILE = (
    EVALUATION_DIR / "evaluation_questions.csv"
)

RESULTS_FILE = (
    EVALUATION_DIR / "benchmark_results.csv"
)


# ==============================
# Benchmark systems
# ==============================

SYSTEMS = [
    "classical_rag",
    "agentic_rag"
]


# ==============================
# Performance fields
# ==============================

METRIC_FIELDS = [

    "latency_seconds",

    "llm_calls",

    "llm_completed",

    "llm_errors",

    "llm_incomplete",

    "llm_calls_with_usage",

    "llm_calls_without_usage",

    "usage_complete",

    "input_tokens",

    "output_tokens",

    "total_tokens",

    "reported_input_tokens",

    "reported_output_tokens",

    "reported_total_tokens"
]


# ==============================
# Output CSV structure
# ==============================

RESULT_FIELDS = [

    "attempt_id",
    "timestamp_utc",

    "protocol_version",

    "question_id",
    "experiment",
    "category",

    "system",
    "model",
    "top_k",

    "question",
    "question_sent",

    "reference_answer",
    "expected_source_types",
    "expected_sources",

    "status",
    "success",
    "error",

    "answer",
    "answer_verified",

    "context_sufficient",
    "rewrite_count",
    "reflection_count",

    "citation_count",
    "retrieved_source_count",

    "source_types",
    "cited_source_types",

    "selected_tools",
    "used_tools",

    "sql_queries",
    "sql_row_count",

    "sources_json",
    "cited_sources_json",

    "tool_errors",
    "trace"

] + METRIC_FIELDS


# ==============================
# JSON serialization
# ==============================

def to_json(value):

    return json.dumps(
        value,
        ensure_ascii=False,
        default=str
    )


# ==============================
# Load evaluation questions
# ==============================

def load_questions():

    if not QUESTIONS_FILE.exists():

        raise FileNotFoundError(
            f"Questions file not found: {QUESTIONS_FILE}"
        )

    with QUESTIONS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        questions = list(
            csv.DictReader(file)
        )

    required_fields = [
        "question_id",
        "experiment",
        "category",
        "question",
        "expected_source_types",
        "expected_sources",
        "reference_answer"
    ]

    seen_ids = set()

    for question in questions:

        for field in required_fields:

            if not question.get(field):

                raise ValueError(
                    f"Missing evaluation field: {field}"
                )

        question_id = question["question_id"]

        if question_id in seen_ids:

            raise ValueError(
                f"Duplicate question ID: {question_id}"
            )

        seen_ids.add(question_id)

        if question["experiment"] not in ("A", "B"):

            raise ValueError(
                f"Invalid experiment: {question['experiment']}"
            )

    return questions


# ==============================
# Load completed executions
# ==============================

def load_completed_results():

    completed = set()

    if not RESULTS_FILE.exists():

        return completed

    if RESULTS_FILE.stat().st_size == 0:

        return completed

    with RESULTS_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != RESULT_FIELDS:

            raise ValueError(
                "Existing benchmark CSV has incompatible columns."
            )

        for row in reader:

            if (
                row["status"] == "completed"
                and row["protocol_version"] == "1"
            ):

                completed.add((
                    row["experiment"],
                    row["question_id"],
                    row["system"]
                ))

    return completed


# ==============================
# Save execution immediately
# ==============================

def save_result(row):

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    write_header = (
        not RESULTS_FILE.exists()
        or RESULTS_FILE.stat().st_size == 0
    )

    with RESULTS_FILE.open(
        "a",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=RESULT_FIELDS
        )

        if write_header:

            writer.writeheader()

        writer.writerow(row)

        file.flush()

        os.fsync(file.fileno())


# ==============================
# Detect rate limit failures
# ==============================

def is_rate_limited(result):

    diagnostics = to_json([

        result.get("error"),

        result.get("trace", []),

        result.get("tool_errors", [])

    ]).lower()

    indicators = [
        "api_rate_limit",
        "google ratelimiterror",
        "googleratelimiterror",
        "ratelimiterror",
        "resourceexhausted",
        "too many requests",
        "rate limit reached"
    ]

    return any(
        indicator in diagnostics
        for indicator in indicators
    )


# ==============================
# Classify execution status
# ==============================

def classify_status(result, metrics):

    if is_rate_limited(result):

        return "technical_failure"

    if result.get("success") is True:

        return "completed"

    technical_errors = {

        "REQUEST_TIMEOUT",

        "CONNECTION_ERROR",

        "API_UNAVAILABLE",

        "API_AUTH_ERROR",

        "INVALID_API_REQUEST",

        "MODEL_UNAVAILABLE",

        "AGENT_EXECUTION_ERROR",

        "RAG_EXECUTION_ERROR",

        "BENCHMARK_EXECUTION_ERROR"
    }

    error = result.get("error")

    if error in technical_errors:

        return "technical_failure"

    if result.get("scope_status") == "classification_error":

        return "technical_failure"

    if metrics.get("llm_errors", 0) > 0:

        return "technical_failure"

    diagnostics = to_json(
        result.get("tool_errors", [])
    ).upper()

    if any(
        code in diagnostics
        for code in (
            "REQUEST_TIMEOUT",
            "CONNECTION_ERROR",
            "API_RATE_LIMIT",
            "API_UNAVAILABLE"
        )
    ):

        return "technical_failure"

    # Insufficient context or failed answer verification
    # remain genuine benchmark outcomes.

    return "completed"


# ==============================
# Extract source types
# ==============================

def extract_source_types(sources):

    return sorted({

        source.get("source_type", "document")

        for source in sources

        if isinstance(source, dict)
    })


# ==============================
# Verify experimental restrictions
# ==============================

def protocol_respected(
    experiment,
    system,
    result
):

    if experiment != "A":

        return True

    if system == "agentic_rag":

        selected_tools = set(
            result.get("selected_tools", [])
        )

        used_tools = set(
            result.get("used_tools", [])
        )

        allowed = {
            "document_retrieval"
        }

        if not selected_tools.issubset(allowed):

            return False

        if not used_tools.issubset(allowed):

            return False

    source_types = set(
        extract_source_types(
            result.get("sources", [])
        )
    )

    return source_types.issubset({
        "document"
    })


# ==============================
# Execute one benchmark question
# ==============================

def execute_question(
    question_data,
    system,
    agent,
    rag
):

    question = question_data["question"]

    # Apply the same language instruction to both systems

    question_sent = (
        question + "\nPlease answer in English."
    )

    metrics = {}

    try:

        with measure_execution() as metrics:

            if system == "classical_rag":

                result = rag.safe_rag_answer(
                    question_sent
                )

            else:

                # No thread_id:
                # Every question is independent

                result = agent.run(
                    question_sent
                )

    except Exception as exception:

        result = {

            "success": False,

            "answer": "Benchmark execution failed.",

            "error": "BENCHMARK_EXECUTION_ERROR",

            "sources": [],

            "trace": [
                type(exception).__name__
            ]
        }

    sources = result.get(
        "sources", []
    )

    cited_sources = result.get(
        "cited_sources", []
    )

    status = classify_status(
        result,
        metrics
    )

    if not protocol_respected(

        question_data["experiment"],

        system,

        result
    ):

        status = "protocol_violation"

    # ==============================
    # Build result row
    # ==============================

    row = {

        "attempt_id": uuid4().hex,

        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "protocol_version": "1",

        "question_id": question_data["question_id"],

        "experiment": question_data["experiment"],

        "category": question_data["category"],

        "system": system,

        "model": GEMINI_MODEL,

        "top_k": TOP_K,

        "question": question,

        "question_sent": question_sent,

        "reference_answer": question_data["reference_answer"],

        "expected_source_types": (
            question_data["expected_source_types"]
        ),

        "expected_sources": (
            question_data["expected_sources"]
        ),

        "status": status,

        "success": result.get("success", False),

        "error": result.get("error"),

        "answer": result.get("answer", ""),

        "answer_verified": result.get("answer_verified"),

        "context_sufficient": result.get("context_sufficient"),

        "rewrite_count": result.get("rewrite_count", 0),

        "reflection_count": result.get("reflection_count", 0),

        "citation_count": result.get("citation_count"),

        "retrieved_source_count": len(sources),

        "source_types": to_json(
            extract_source_types(sources)
        ),

        "cited_source_types": to_json(
            extract_source_types(cited_sources)
        ),

        "selected_tools": to_json(
            result.get("selected_tools", [])
        ),

        "used_tools": to_json(
            result.get("used_tools", [])
        ),

        "sql_queries": to_json(
            result.get("sql_queries", [])
        ),

        "sql_row_count": result.get("sql_row_count", 0),

        "sources_json": to_json(sources),

        "cited_sources_json": to_json(cited_sources),

        "tool_errors": to_json(
            result.get("tool_errors", [])
        ),

        "trace": to_json(
            result.get("trace", [])
        )
    }

    for field in METRIC_FIELDS:

        row[field] = metrics.get(field)

    return row


# ==============================
# Display execution summary
# ==============================

def print_summary(row):

    print("\nQuestion ID:", row["question_id"])

    print("System:", row["system"])

    print("Status:", row["status"])

    print("Success:", row["success"])

    print("Latency:", row["latency_seconds"])

    print("LLM calls:", row["llm_calls"])

    print("Total tokens:", row["total_tokens"])

    print("Usage complete:", row["usage_complete"])

    print("Sources:", row["source_types"])

    print("Error:", row["error"])


# ==============================
# Build pending executions
# ==============================

def build_pending(
    questions,
    experiment,
    completed
):

    pending = []

    selected_questions = [
        question
        for question in questions
        if question["experiment"] == experiment
    ]

    for index, question in enumerate(
        selected_questions
    ):

        # Alternate execution order to reduce
        # systematic ordering effects

        systems = (
            SYSTEMS
            if index % 2 == 0
            else list(reversed(SYSTEMS))
        )

        for system in systems:

            key = (
                experiment,
                question["question_id"],
                system
            )

            if key not in completed:

                pending.append((
                    question,
                    system
                ))

    return pending


# ==============================
# Main benchmark
# ==============================

def main():

    parser = argparse.ArgumentParser(
        description="AgenticRAG comparative benchmark"
    )

    parser.add_argument(
        "--experiment",
        choices=["A", "B"],
        default="A"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=4,
        help="Maximum new executions in this run"
    )

    args = parser.parse_args()

    if args.limit < 1:

        parser.error(
            "--limit must be greater than zero"
        )

    questions = load_questions()

    completed = load_completed_results()

    pending = build_pending(
        questions,
        args.experiment,
        completed
    )

    print("\n=== AGENTICRAG BENCHMARK ===")

    print("Experiment:", args.experiment)

    print("Remaining executions:", len(pending))

    print("Maximum new executions:", args.limit)

    if not pending:

        print("All executions already completed.")

        return

    # ==============================
    # Initialize evaluation mode
    # ==============================

    if args.experiment == "A":

        agent = AgentGraph(
            allowed_tools={
                "document_retrieval"
            }
        )

    else:

        agent = AgentGraph()

    # Reuse exactly the same RAG service

    rag = agent.nodes.tools.rag_service

    print(
        "Available agent tools:",
        list(agent.nodes.registered_tools)
    )

    # Warm up retrieval outside timed measurements

    rag.retriever.invoke(
        "Random Forest"
    )

    # ==============================
    # Execute pending evaluations
    # ==============================

    for question, system in pending[:args.limit]:

        print("\n" + "=" * 60)

        print(
            f"Running {question['question_id']} "
            f"with {system}"
        )

        row = execute_question(
            question,
            system,
            agent,
            rag
        )

        save_result(row)

        print_summary(row)

        print("Result saved successfully.")

        # Stop when infrastructure or protocol fails

        if row["status"] != "completed":

            print(
                "\nBenchmark paused. "
                "Run the command again after resolving the issue."
            )

            break

    print("\nResults file:", RESULTS_FILE)


if __name__ == "__main__":

    main()