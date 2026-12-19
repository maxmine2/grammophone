from __future__ import annotations

from pathlib import Path

import pytest

from grammophone.config import Config
from grammophone.llm.arbiter import arbitrate_spans
from grammophone.llm.base import Question
from grammophone.llm.manager import AskResult, LLMManager
from grammophone.pipeline import run_pipeline
from grammophone.types import Sentence, Span


class _FakeBackend:
    name = "fake"


class _FakeManager:
    def __init__(self, answers, ok=True, status="ok", cost=0.001):
        self.backends = [_FakeBackend()]
        self.answers = answers
        self.ok = ok
        self.status = status
        self.cost = cost
        self.calls = 0
        self.last_state = ""
        self.last_questions = []

    def ask(self, state_text, questions, budget=None):
        self.calls += 1
        self.last_state = state_text
        self.last_questions = questions
        return AskResult(
            ok=self.ok,
            status=self.status,
            backend="fake",
            answers=self.answers,
            cost_usd=self.cost if self.ok else 0.0,
        )


def test_arbiter_accepts_alt_and_keep_and_budget_skip() -> None:
    sent = Sentence(
        idx=0, text="Он тоже пришёл.", o_tokens=["Он", "тоже", "пришёл", "."]
    )
    w_by = {0: list(sent.o_tokens)}
    span = Span(
        start=1,
        end=2,
        alts=[["то", "же"]],
        source="rules:conj_split",
        type="conj_split",
        sentence_idx=0,
        triggers=["pairs"],
    )
    manager = _FakeManager({"s0_q0": ("alt0", 0.9)})
    result = arbitrate_spans([sent], w_by, [span], Config(), manager=manager)
    assert len(result.edits_by_sentence[0]) == 1
    edit = result.edits_by_sentence[0][0]
    assert (edit.start, edit.end, edit.repl) == (1, 2, ["то", "же"])
    assert (edit.type, edit.source, edit.ambiguous) == (
        "conj_split",
        "rules:conj_split",
        True,
    )
    assert result.cost_usd == pytest.approx(0.001)
    assert "тоже" in manager.last_state
    assert manager.last_questions[0].qid == "s0_q0"
    assert "keep" in manager.last_questions[0].criteria

    keep_manager = _FakeManager({"s0_q0": ("keep", 0.8)})
    kept = arbitrate_spans([sent], w_by, [span], Config(), manager=keep_manager)
    assert kept.edits_by_sentence[0] == []
    assert kept.candidates[0]["status"] == "arbitrated-no"
    assert kept.candidates[0]["reason"] == "llm-keep"

    skipped = _FakeManager({}, ok=False, status="skipped-budget", cost=0.0)
    skipped_res = arbitrate_spans(
        [sent], w_by, [span], Config(), manager=skipped
    )
    assert skipped_res.edits_by_sentence[0] == []
    assert skipped_res.candidates[0]["status"] == "skipped-budget"

    local = arbitrate_spans(
        [sent], w_by, [span], Config(), manager=LLMManager([])
    )
    assert local.candidates[0]["status"] == "arbitrated-no"
    assert local.candidates[0]["reason"] == "local-only"


def test_arbiter_question_includes_fragment() -> None:
    sent = Sentence(
        idx=0,
        text="Он тоже пришёл.",
        o_tokens=["Он", "тоже", "пришёл", "."],
    )
    w_by = {0: list(sent.o_tokens)}
    span = Span(
        start=1,
        end=2,
        alts=[["то", "же"]],
        source="rules:conj_split",
        type="conj_split",
        sentence_idx=0,
    )
    manager = _FakeManager({"s0_q0": ("alt0", 0.9)})
    arbitrate_spans([sent], w_by, [span], Config(), manager=manager)
    question: Question = manager.last_questions[0]
    assert "тоже" in question.instructions
    assert set(question.criteria) == {"keep", "alt0"}


def test_pipeline_arbitration_applies_llm_choice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "grammophone.modules.spelling.sage_correct", lambda texts: list(texts)
    )
    monkeypatch.setattr(
        "grammophone.modules.context.get_stanza_pipeline",
        lambda device="auto": None,
    )
    manager = _FakeManager({"s0_q0": ("alt0", 0.9)}, cost=0.002)
    monkeypatch.setattr(
        "grammophone.llm.arbiter.build_manager", lambda mode: manager
    )
    inp = tmp_path / "in.txt"
    inp.write_text("Он тоже пришёл.\n", encoding="utf-8")
    out = tmp_path / "out.m2"
    debug = tmp_path / "debug.json"
    config = Config(
        modules=("spelling", "rules"),
        llm_backend="auto",
        debug_json=str(debug),
    )
    result = run_pipeline(inp, out, config)
    edits = result.edits_by_sentence[0]
    assert len(edits) == 1
    edit = edits[0]
    assert (edit.start, edit.end, edit.repl, edit.type) == (
        1,
        2,
        ["то", "же"],
        "conj_split",
    )
    assert result.llm_cost_usd == pytest.approx(0.002)
    m2_text = out.read_text(encoding="utf-8")
    assert "A 1 2|||conj_split|||то же|||REQUIRED|||-NONE-|||0" in m2_text
