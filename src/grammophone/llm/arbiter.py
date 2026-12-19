"""Budgeted LLM arbitration of ambiguous W-frame spans."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from grammophone.budget import Budget
from grammophone.config import Config
from grammophone.llm.base import Question
from grammophone.llm.manager import LLMManager, build_manager
from grammophone.llm.prompts import question_for_span
from grammophone.logging_utils import get_logger
from grammophone.m2 import detokenize
from grammophone.types import FRAME_W, Edit, Sentence, Span

logger = get_logger(__name__)

MAX_QUESTIONS = 40


@dataclass
class ArbitrationResult:
    edits_by_sentence: dict[int, list[Edit]] = field(default_factory=dict)
    candidates: list[dict[str, object]] = field(default_factory=list)
    cost_usd: float = 0.0


def _candidate(
    sent_idx: int, span: Span, status: str, reason: str
) -> dict[str, object]:
    return {
        "sent_idx": sent_idx,
        "start": span.start,
        "end": span.end,
        "repl": list(span.alts[0]) if span.alts else [],
        "source": span.source,
        "slug": span.type,
        "type": span.type,
        "conf": span.conf,
        "status": status,
        "reason": reason,
        "frame": "W",
    }


def _mark_all(
    result: ArbitrationResult,
    spans: Sequence[tuple[int, Span]],
    status: str,
    reason: str,
) -> None:
    for sent_idx, span in spans:
        result.candidates.append(_candidate(sent_idx, span, status, reason))


def arbitrate_spans(
    sentences: Sequence[Sentence],
    w_by_sentence: dict[int, list[str]],
    spans: Sequence[Span],
    config: Config,
    manager: LLMManager | None = None,
    budget: Budget | None = None,
) -> ArbitrationResult:
    """Ask the configured LLM backend about ambiguous spans; fail soft."""

    result = ArbitrationResult(
        edits_by_sentence={sent.idx: [] for sent in sentences}
    )
    if not spans:
        return result
    if manager is None:
        manager = build_manager(config.llm_backend)
    if not getattr(manager, "backends", None):
        _mark_all(
            result,
            [(span.sentence_idx, span) for span in spans],
            "arbitrated-no",
            "local-only",
        )
        return result
    if budget is None:
        budget = Budget(config.budget_usd)
    spans_by_sentence: dict[int, list[Span]] = {}
    for span in spans:
        if not span.alts:
            result.candidates.append(
                _candidate(span.sentence_idx, span, "arbitrated-no", "no-alts")
            )
            continue
        spans_by_sentence.setdefault(span.sentence_idx, []).append(span)
    group_size = max(1, config.group_sentences)
    for start in range(0, len(sentences), group_size):
        chunk_sentences = sentences[start:start + group_size]
        chunk_idx = {s.idx for s in chunk_sentences}
        chunk_spans = [
            (sent_idx, span)
            for sent_idx in sorted(chunk_idx)
            for span in spans_by_sentence.get(sent_idx, [])
        ]
        if not chunk_spans:
            continue
        state_text = "\n".join(
            detokenize(w_by_sentence.get(s.idx, s.o_tokens))
            for s in chunk_sentences
        )
        questions: list[Question] = []
        mapping: dict[str, tuple[int, Span]] = {}
        for sent_idx, span in chunk_spans:
            qid = f"s{sent_idx}_q{len(questions)}"
            question = question_for_span(
                qid, span, w_by_sentence.get(sent_idx, [])
            )
            if question is None:
                result.candidates.append(
                    _candidate(sent_idx, span, "arbitrated-no", "no-alts")
                )
                continue
            questions.append(question)
            mapping[qid] = (sent_idx, span)
        for offset in range(0, len(questions), MAX_QUESTIONS):
            chunk_questions = questions[offset:offset + MAX_QUESTIONS]
            chunk_pairs = [
                mapping[q.qid] for q in chunk_questions
            ]
            try:
                ask = manager.ask(state_text, chunk_questions, budget)
            except Exception as exc:  # noqa: BLE001 - fail soft
                logger.warning("LLM arbitration failed: %s", exc)
                _mark_all(result, chunk_pairs, "arbitrated-no", "llm-error")
                continue
            result.cost_usd += ask.cost_usd
            if ask.status == "skipped-budget":
                _mark_all(result, chunk_pairs, "skipped-budget", "budget")
                continue
            if not ask.ok:
                reason = ask.status or "llm-error"
                _mark_all(result, chunk_pairs, "arbitrated-no", reason)
                continue
            for question in chunk_questions:
                sent_idx, span = mapping[question.qid]
                choice, conf = ask.answers.get(question.qid, (None, 0.0))
                if not isinstance(choice, str) or not choice:
                    result.candidates.append(
                        _candidate(
                            sent_idx, span, "arbitrated-no", "no-answer"
                        )
                    )
                    continue
                if choice == "keep":
                    result.candidates.append(
                        _candidate(
                            sent_idx, span, "arbitrated-no", "llm-keep"
                        )
                    )
                    continue
                if not choice.startswith("alt"):
                    result.candidates.append(
                        _candidate(
                            sent_idx, span, "arbitrated-no", "invalid-choice"
                        )
                    )
                    continue
                try:
                    alt_idx = int(choice[3:])
                except ValueError:
                    alt_idx = -1
                if alt_idx < 0 or alt_idx >= len(span.alts):
                    result.candidates.append(
                        _candidate(
                            sent_idx, span, "arbitrated-no", "invalid-choice"
                        )
                    )
                    continue
                alt = list(span.alts[alt_idx])
                result.edits_by_sentence[sent_idx].append(
                    Edit(
                        start=span.start,
                        end=span.end,
                        repl=alt,
                        type=span.type,
                        source=span.source,
                        conf=float(conf),
                        frame=FRAME_W,
                        ambiguous=True,
                        alts=[list(a) for a in span.alts],
                        triggers=list(span.triggers),
                    )
                )
    return result
