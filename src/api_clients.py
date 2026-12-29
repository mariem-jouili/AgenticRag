import time
import requests

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import (
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    GEMINI_TIMEOUT_SECONDS,
    GEMINI_MAX_RETRIES,
    TAVILY_API_KEY,
    WEB_TOP_K,
    TAVILY_CONNECT_TIMEOUT,
    TAVILY_READ_TIMEOUT,
    TAVILY_MAX_ATTEMPTS,
    API_RETRY_DELAY
)

from src.guardrails import InputGuardrails

from src.evaluation_metrics import EVALUATION_CALLBACK


# ==============================
# Gemini client
# ==============================

def create_gemini_model():

    return ChatGoogleGenerativeAI(

        model=GEMINI_MODEL,

        google_api_key=GOOGLE_API_KEY,

        timeout=GEMINI_TIMEOUT_SECONDS,

        max_retries=GEMINI_MAX_RETRIES,

        # Evaluation instrumentation
        # Inactive outside a measurement session

        callbacks=[EVALUATION_CALLBACK]
    )


# ==============================
# Tavily client
# ==============================

def search_tavily(query):

    # Validate search query

    query = InputGuardrails.validate_question(
        query
    )

    # Validate API configuration

    if not TAVILY_API_KEY:

        raise ValueError(
            "Tavily API key is missing."
        )

    # Request headers

    headers = {
        "Authorization": f"Bearer {TAVILY_API_KEY}",
        "Content-Type": "application/json"
    }

    # Request payload

    payload = {
        "query": query,
        "max_results": WEB_TOP_K,
        "search_depth": "basic",
        "include_answer": False,
        "include_raw_content": False
    }

    # ==============================
    # Retry mechanism
    # ==============================

    for attempt in range(TAVILY_MAX_ATTEMPTS):

        try:

            response = requests.post(

                "https://api.tavily.com/search",

                headers=headers,

                json=payload,

                timeout=(
                    TAVILY_CONNECT_TIMEOUT,
                    TAVILY_READ_TIMEOUT
                ),

                allow_redirects=False
            )

        # ==============================
        # Timeout handling
        # ==============================

        except requests.exceptions.Timeout:

            if attempt == TAVILY_MAX_ATTEMPTS - 1:

                raise TimeoutError(
                    "Tavily request timed out."
                ) from None

        # ==============================
        # Connection error handling
        # ==============================

        except requests.exceptions.ConnectionError:

            if attempt == TAVILY_MAX_ATTEMPTS - 1:

                raise ConnectionError(
                    "Tavily connection failed."
                ) from None

        else:

            # ==============================
            # Successful response
            # ==============================

            if response.status_code == 200:

                result = response.json()

                # Validate response structure

                if (
                    not isinstance(result, dict)
                    or not isinstance(
                        result.get("results"),
                        list
                    )
                ):

                    raise RuntimeError(
                        "Invalid Tavily response."
                    )

                return result

            # ==============================
            # Retry temporary API failures
            # ==============================

            if response.status_code not in (
                429,
                500,
                502,
                503,
                504
            ):

                raise RuntimeError(
                    f"Tavily API error: "
                    f"{response.status_code}"
                )

            # Maximum attempts reached

            if attempt == TAVILY_MAX_ATTEMPTS - 1:

                raise RuntimeError(
                    "Tavily API unavailable."
                )

        # Wait before another attempt

        time.sleep(API_RETRY_DELAY)

    raise RuntimeError(
        "Tavily search failed."
    )


# ==============================
# Detect API rate limit errors
# ==============================

def is_rate_limit_error(error: Exception) -> bool:

    seen = set()

    while error is not None and id(error) not in seen:

        seen.add(id(error))

        # Detect known rate limit exception types

        if type(error).__name__ in (
            "GoogleRateLimitError",
            "RateLimitError",
            "ResourceExhausted",
            "TooManyRequests"
        ):

            return True

        # Detect HTTP status code

        if getattr(error, "status_code", None) == 429:

            return True

        # Detect provider error code

        if getattr(error, "code", None) == 429:

            return True

        # Detect HTTP response status

        response = getattr(
            error,
            "response",
            None
        )

        if getattr(
            response,
            "status_code",
            None
        ) == 429:

            return True

        # Inspect nested exceptions

        error = (
            error.__cause__
            or error.__context__
        )

    return False