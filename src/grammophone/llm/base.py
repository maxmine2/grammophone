"""Shared LLM request/response data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Question:
    qid: str
    instructions: str
    criteria: dict[str, str]


@dataclass
class BackendResult:
    ok: bool
    status_code: int | None = None
    state_key: str | None = None
    raw_json: Any = None
    raw_text: str = ""
    answers: dict[str, tuple[str | None, float]] = field(default_factory=dict)
    usage_input_tokens: int | None = None
    error: str = ""
    error_kind: str = ""

    def answer(self, qid: str) -> tuple[str | None, float]:
        return self.answers.get(qid, (None, 0.0))
