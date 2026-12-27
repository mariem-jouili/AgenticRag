from collections import deque
from threading import RLock
from typing import TypedDict

from src.config import (
    MAX_MEMORY_TURNS,
    MAX_MEMORY_TEXT_CHARS
)


# ==============================
# Conversation turn structure
# ==============================

class ConversationTurn(TypedDict):

    question: str
    resolved_question: str
    answer: str


# ==============================
# Conversation memory
# ==============================

class ConversationMemory:

    def __init__(
        self,
        max_turns: int = MAX_MEMORY_TURNS
    ):

        if max_turns < 1:
            raise ValueError(
                "max_turns must be positive."
            )

        self.max_turns = max_turns

        self._histories: dict[
            str, deque[ConversationTurn]
        ] = {}

        self._lock = RLock()

    # ==============================
    # Validate thread identifier
    # ==============================

    @staticmethod
    def validate_thread_id(thread_id):

        if (
            not isinstance(thread_id, str)
            or not thread_id.strip()
        ):
            raise ValueError(
                "Invalid conversation identifier."
            )

        return thread_id.strip()

    # ==============================
    # Retrieve conversation history
    # ==============================

    def get_history(
        self,
        thread_id: str
    ) -> list[ConversationTurn]:

        thread_id = self.validate_thread_id(
            thread_id
        )

        with self._lock:

            history = self._histories.get(
                thread_id, []
            )

            return [
                turn.copy()
                for turn in history
            ]

    # ==============================
    # Store verified conversation turn
    # ==============================

    def remember(
        self,
        thread_id: str,
        question: str,
        resolved_question: str,
        answer: str,
        verified: bool
    ) -> bool:

        thread_id = self.validate_thread_id(
            thread_id
        )

        # Never store unverified answers

        if not verified:
            return False

        if not question.strip() or not answer.strip():
            return False

        turn: ConversationTurn = {
            "question": question.strip()[
                :MAX_MEMORY_TEXT_CHARS
            ],

            "resolved_question": (
                resolved_question.strip()
                or question.strip()
            )[:MAX_MEMORY_TEXT_CHARS],

            "answer": answer.strip()[
                :MAX_MEMORY_TEXT_CHARS
            ]
        }

        with self._lock:

            if thread_id not in self._histories:

                self._histories[thread_id] = deque(
                    maxlen=self.max_turns
                )

            self._histories[thread_id].append(
                turn
            )

        return True

    # ==============================
    # Clear specific conversation
    # ==============================

    def clear(
        self,
        thread_id: str
    ):

        thread_id = self.validate_thread_id(
            thread_id
        )

        with self._lock:

            self._histories.pop(
                thread_id,
                None
            )

    # ==============================
    # Count stored turns
    # ==============================

    def count(
        self,
        thread_id: str
    ) -> int:

        return len(
            self.get_history(thread_id)
        )