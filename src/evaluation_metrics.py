import time

from contextlib import contextmanager
from threading import RLock

from langchain_core.callbacks import BaseCallbackHandler


class EvaluationMetrics(BaseCallbackHandler):

    run_inline = True

    def __init__(self):

        self.lock = RLock()

        self.active = False

        self.start_time = None

        self.runs = {}

    # ==============================
    # Start measurement
    # ==============================

    def start(self):

        with self.lock:

            if self.active:

                raise RuntimeError(
                    "An evaluation is already running."
                )

            self.runs = {}

            self.start_time = time.perf_counter()

            self.active = True

    # ==============================
    # Register LLM call
    # ==============================

    def register_call(self, run_id):

        with self.lock:

            if not self.active:

                return

            if run_id not in self.runs:

                self.runs[run_id] = {
                    "status": "running",
                    "usage": None
                }

    # ==============================
    # Chat model callback
    # ==============================

    def on_chat_model_start(
        self,
        serialized,
        messages,
        *,
        run_id,
        **kwargs
    ):

        self.register_call(run_id)

    # ==============================
    # Standard LLM callback
    # ==============================

    def on_llm_start(
        self,
        serialized,
        prompts,
        *,
        run_id,
        **kwargs
    ):

        self.register_call(run_id)

    # ==============================
    # Extract provider token usage
    # ==============================

    @staticmethod
    def extract_usage(response):

        generations = getattr(
            response,
            "generations",
            []
        )

        # Evaluation uses single-question invocations

        if len(generations) != 1:

            return None

        if not generations[0]:

            return None

        generation = generations[0][0]

        message = getattr(
            generation,
            "message",
            None
        )

        usage = getattr(
            message,
            "usage_metadata",
            None
        )

        if not isinstance(usage, dict):

            return None

        token_fields = (
            "input_tokens",
            "output_tokens",
            "total_tokens"
        )

        values = {}

        for field in token_fields:

            value = usage.get(field)

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):

                return None

            values[field] = value

        return values

    # ==============================
    # Successful LLM call
    # ==============================

    def on_llm_end(
        self,
        response,
        *,
        run_id,
        **kwargs
    ):

        with self.lock:

            if not self.active:

                return

            run = self.runs.get(run_id)

            if run is None:

                return

            if run["status"] != "running":

                return

            run["status"] = "completed"

            run["usage"] = self.extract_usage(
                response
            )

    # ==============================
    # Failed LLM call
    # ==============================

    def on_llm_error(
        self,
        error,
        *,
        run_id,
        **kwargs
    ):

        with self.lock:

            if not self.active:

                return

            run = self.runs.get(run_id)

            if run is None:

                return

            if run["status"] != "running":

                return

            run["status"] = "failed"

    # ==============================
    # Stop measurement
    # ==============================

    def stop(self):

        with self.lock:

            if not self.active:

                raise RuntimeError(
                    "No evaluation is running."
                )

            latency = (
                time.perf_counter()
                - self.start_time
            )

            self.active = False

            runs = list(
                self.runs.values()
            )

            # LLM call statistics

            llm_calls = len(runs)

            llm_completed = sum(
                run["status"] == "completed"
                for run in runs
            )

            llm_errors = sum(
                run["status"] == "failed"
                for run in runs
            )

            llm_incomplete = sum(
                run["status"] == "running"
                for run in runs
            )

            # Token usage statistics

            available_usage = [
                run["usage"]
                for run in runs
                if run["usage"] is not None
            ]

            calls_with_usage = len(
                available_usage
            )

            calls_without_usage = (
                llm_calls - calls_with_usage
            )

            input_tokens = sum(
                usage["input_tokens"]
                for usage in available_usage
            )

            output_tokens = sum(
                usage["output_tokens"]
                for usage in available_usage
            )

            total_tokens = sum(
                usage["total_tokens"]
                for usage in available_usage
            )

            # Missing metadata must not be treated as zero

            usage_complete = (
                calls_without_usage == 0
            )

            metrics = {

                "latency_seconds": round(
                    latency,
                    4
                ),

                "llm_calls": llm_calls,

                "llm_completed": llm_completed,

                "llm_errors": llm_errors,

                "llm_incomplete": llm_incomplete,

                "llm_calls_with_usage": calls_with_usage,

                "llm_calls_without_usage": calls_without_usage,

                "usage_complete": usage_complete,

                "input_tokens": (
                    input_tokens
                    if usage_complete
                    else None
                ),

                "output_tokens": (
                    output_tokens
                    if usage_complete
                    else None
                ),

                "total_tokens": (
                    total_tokens
                    if usage_complete
                    else None
                ),

                # Keep known token counts even when incomplete

                "reported_input_tokens": input_tokens,

                "reported_output_tokens": output_tokens,

                "reported_total_tokens": total_tokens
            }

            self.runs = {}

            self.start_time = None

            return metrics


# ==============================
# Shared evaluation callback
# ==============================

EVALUATION_CALLBACK = EvaluationMetrics()


# ==============================
# Measurement context manager
# ==============================

@contextmanager
def measure_execution():

    metrics = {}

    EVALUATION_CALLBACK.start()

    try:

        yield metrics

    finally:

        metrics.update(
            EVALUATION_CALLBACK.stop()
        )