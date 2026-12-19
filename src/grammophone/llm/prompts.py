"""Prompt/question construction for ambiguous spans."""

from __future__ import annotations

from grammophone.llm.base import Question
from grammophone.types import Span


def fragment_context(w_tokens: list[str], start: int, end: int, radius: int = 6) -> str:
    lo = max(0, start - radius)
    hi = min(len(w_tokens), end + radius)
    return " ".join(w_tokens[lo:hi])


def question_for_span(qid: str, span: Span, w_tokens: list[str]) -> Question | None:
    if not span.alts:
        return None
    original = w_tokens[span.start:span.end]
    criteria: dict[str, str] = {
        "keep": "Keep the original wording: " + " ".join(original)
    }
    for idx, alt in enumerate(span.alts):
        criteria[f"alt{idx}"] = "Use this variant: " + " ".join(alt)
    fragment = fragment_context(w_tokens, span.start, span.end)
    instructions = (
        "Choose the correct option for the marked fragment in the Russian "
        f"sentence. Error type: {span.type}. Fragment: {fragment}. "
        "Return exactly one option id from criteria."
    )
    return Question(qid=qid, instructions=instructions, criteria=criteria)
