from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    HumanMessage
)

from langchain_core.outputs import (
    ChatGeneration,
    LLMResult
)

from src.evaluation_metrics import (
    EVALUATION_CALLBACK,
    measure_execution
)


# ==============================
# Simulate LLM call
# ==============================

def start_call():

    run_id = uuid4()

    EVALUATION_CALLBACK.on_chat_model_start(
        {},
        [[HumanMessage(content="Test question")]],
        run_id=run_id
    )

    return run_id


def complete_call(
    run_id,
    input_tokens=None,
    output_tokens=None
):

    usage = None

    if (
        input_tokens is not None
        and output_tokens is not None
    ):

        usage = {

            "input_tokens": input_tokens,

            "output_tokens": output_tokens,

            "total_tokens": (
                input_tokens + output_tokens
            )
        }

    message = AIMessage(
        content="Simulated answer.",
        usage_metadata=usage
    )

    response = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=message
                )
            ]
        ]
    )

    EVALUATION_CALLBACK.on_llm_end(
        response,
        run_id=run_id
    )


# ==============================
# TEST 1: Successful token counting
# ==============================

def test_token_counting():

    print("\n=== TEST 1: TOKEN COUNTING ===")

    with measure_execution() as metrics:

        first_call = start_call()

        complete_call(
            first_call,
            input_tokens=100,
            output_tokens=30
        )

        second_call = start_call()

        complete_call(
            second_call,
            input_tokens=200,
            output_tokens=50
        )

    print(metrics)

    assert metrics["llm_calls"] == 2

    assert metrics["llm_completed"] == 2

    assert metrics["input_tokens"] == 300

    assert metrics["output_tokens"] == 80

    assert metrics["total_tokens"] == 380

    assert metrics["llm_errors"] == 0

    assert metrics["usage_complete"] is True

    assert metrics["latency_seconds"] >= 0

    print("TEST 1 PASSED!")


# ==============================
# TEST 2: Duplicate callback events
# ==============================

def test_duplicate_callbacks():

    print("\n=== TEST 2: DUPLICATE CALLBACKS ===")

    with measure_execution() as metrics:

        run_id = start_call()

        # Duplicate start event

        EVALUATION_CALLBACK.on_chat_model_start(
            {},
            [[HumanMessage(content="Test question")]],
            run_id=run_id
        )

        complete_call(
            run_id,
            input_tokens=100,
            output_tokens=20
        )

        # Duplicate completion event

        complete_call(
            run_id,
            input_tokens=100,
            output_tokens=20
        )

    assert metrics["llm_calls"] == 1

    assert metrics["total_tokens"] == 120

    print("Duplicate events counted only once.")

    print("TEST 2 PASSED!")


# ==============================
# TEST 3: Missing token metadata
# ==============================

def test_missing_usage():

    print("\n=== TEST 3: MISSING TOKEN METADATA ===")

    with measure_execution() as metrics:

        run_id = start_call()

        complete_call(run_id)

    assert metrics["llm_calls"] == 1

    assert metrics["llm_completed"] == 1

    assert metrics["llm_calls_without_usage"] == 1

    assert metrics["usage_complete"] is False

    assert metrics["input_tokens"] is None

    assert metrics["output_tokens"] is None

    assert metrics["total_tokens"] is None

    print("Missing tokens are not reported as zero.")

    print("TEST 3 PASSED!")


# ==============================
# TEST 4: Failed LLM call
# ==============================

def test_failed_call():

    print("\n=== TEST 4: FAILED LLM CALL ===")

    with measure_execution() as metrics:

        successful_call = start_call()

        complete_call(
            successful_call,
            input_tokens=150,
            output_tokens=50
        )

        failed_call = start_call()

        EVALUATION_CALLBACK.on_llm_error(
            TimeoutError("Simulated timeout"),
            run_id=failed_call
        )

    assert metrics["llm_calls"] == 2

    assert metrics["llm_completed"] == 1

    assert metrics["llm_errors"] == 1

    assert metrics["usage_complete"] is False

    assert metrics["total_tokens"] is None

    assert metrics["reported_total_tokens"] == 200

    print("Failed call recorded.")

    print("Known token consumption preserved.")

    print("TEST 4 PASSED!")


# ==============================
# TEST 5: Reset between evaluations
# ==============================

def test_metrics_reset():

    print("\n=== TEST 5: METRICS RESET ===")

    with measure_execution() as first_metrics:

        run_id = start_call()

        complete_call(
            run_id,
            input_tokens=100,
            output_tokens=20
        )

    with measure_execution() as second_metrics:

        run_id = start_call()

        complete_call(
            run_id,
            input_tokens=50,
            output_tokens=10
        )

    assert first_metrics["llm_calls"] == 1

    assert first_metrics["total_tokens"] == 120

    assert second_metrics["llm_calls"] == 1

    assert second_metrics["total_tokens"] == 60

    print("Independent evaluations preserved.")

    print("TEST 5 PASSED!")


# ==============================
# TEST 6: No active measurement
# ==============================

def test_inactive_callback():

    print("\n=== TEST 6: INACTIVE CALLBACK ===")

    # This call occurs outside an evaluation

    run_id = start_call()

    complete_call(
        run_id,
        input_tokens=100,
        output_tokens=20
    )

    # Start a new measurement without any LLM invocation

    with measure_execution() as metrics:

        pass

    assert metrics["llm_calls"] == 0

    assert metrics["total_tokens"] == 0

    print("Calls outside evaluation are ignored.")

    print("TEST 6 PASSED!")


# ==============================
# Main
# ==============================

def main():

    test_token_counting()

    test_duplicate_callbacks()

    test_missing_usage()

    test_failed_call()

    test_metrics_reset()

    test_inactive_callback()

    print("\n" + "=" * 60)

    print("All evaluation metrics tests passed!")

    print("=" * 60)


if __name__ == "__main__":

    main()