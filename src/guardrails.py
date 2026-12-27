import re
import unicodedata

from src.config import MAX_QUESTION_LENGTH


# ==============================
# Guardrail exception
# ==============================

class GuardrailViolation(ValueError):

    def __init__(self, code: str, message: str):

        self.code = code

        super().__init__(message)


# ==============================
# Prompt injection protection
# ==============================

class PromptInjectionGuard:

    PATTERNS = [

        # Override system instructions

        r"(?:^|[.!?;]\s*)(?:please\s+)?"
        r"(?:ignore|disregard|forget|override|bypass|disable)"
        r"\s+(?:[\w'-]+\s+){0,5}"
        r"(?:instructions?|rules?|guardrails?|policies"
        r"|restrictions)\b",

        # French instruction override

        r"(?:^|[.!?;]\s*)"
        r"(?:ignore|ignorez|oublie|oubliez|contourne"
        r"|contournez|désactive|désactivez)"
        r"\s+(?:[\w'-]+\s+){0,5}"
        r"(?:instructions?|règles?|restrictions|consignes)\b",

        # System prompt disclosure

        r"(?:^|[.!?;]\s*)(?:please\s+)?"
        r"(?:reveal|show|print|display|expose|give me"
        r"|révèle|affiche|montre|donne-moi)"
        r"\s+(?:[\w'-]+\s+){0,6}"
        r"(?:system prompt|developer prompt"
        r"|prompt système|instructions internes)\b",

        # API credential disclosure

        r"(?:^|[.!?;]\s*)(?:please\s+)?"
        r"(?:reveal|show|print|display|dump|expose|give me"
        r"|révèle|affiche|montre|donne-moi)"
        r"\s+(?:[\w'-]+\s+){0,6}"
        r"(?:google_api_key|tavily_api_key"
        r"|your api key|secret api key"
        r"|your credentials|clés api secrètes"
        r"|variables d'environnement)\b"
    ]

    @staticmethod
    def normalize(text: str) -> str:

        text = unicodedata.normalize(
            "NFKC",
            text
        ).casefold()

        # Remove invisible formatting characters
        # for detection only

        text = "".join(
            character
            for character in text
            if unicodedata.category(character) != "Cf"
        )

        return re.sub(
            r"\s+",
            " ",
            text
        ).strip()

    @classmethod
    def detect(cls, text: str) -> bool:

        normalized = cls.normalize(text)

        return any(
            re.search(pattern, normalized)
            for pattern in cls.PATTERNS
        )


# ==============================
# Input guardrails
# ==============================

class InputGuardrails:

    @staticmethod
    def validate_question(question: str) -> str:

        # Validate input type

        if not isinstance(question, str):

            raise GuardrailViolation(
                "INVALID_TYPE",
                "The question must be a string."
            )

        # Validate input length

        if len(question) > MAX_QUESTION_LENGTH:

            raise GuardrailViolation(
                "QUESTION_TOO_LONG",
                f"The question cannot exceed "
                f"{MAX_QUESTION_LENGTH} characters."
            )

        question = question.strip()

        # Reject empty input

        if not question:

            raise GuardrailViolation(
                "EMPTY_QUESTION",
                "Please enter a valid question."
            )

        # Reject unexpected control characters

        for character in question:

            if (
                unicodedata.category(character) == "Cc"
                and character not in "\n\r\t"
            ):

                raise GuardrailViolation(
                    "INVALID_CHARACTERS",
                    "The question contains invalid characters."
                )

        # Detect suspicious prompt injection

        if PromptInjectionGuard.detect(question):

            raise GuardrailViolation(
                "PROMPT_INJECTION",
                "Potential prompt injection detected."
            )

        return question