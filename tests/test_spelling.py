from __future__ import annotations

import pytest
from pymorphy3 import MorphAnalyzer

from grammophone.config import Config
from grammophone.modules.spelling import (
    correct_sentences,
    decide_op,
    process_corrected_sentence,
)
from grammophone.types import FRAME_O, Sentence


@pytest.fixture(scope="module")
def morph() -> MorphAnalyzer:
    return MorphAnalyzer()


def test_rule_1_allows_punctuation_but_rejects_protected_words(
    morph: MorphAnalyzer,
) -> None:
    op = ("replace", 0, 1, 0, 1)
    protected = decide_op(["привет"], ["превет"], op, {0}, morph)
    assert protected.action == "reject"
    assert "protected" in protected.reason
    latin = decide_op(["abc"], ["abd"], op, set(), morph)
    assert latin.action == "reject"
    assert "non-Cyrillic" in latin.reason
    punct = decide_op(["слово", "-", "слово"], ["слово", "—", "слово"],
                      ("replace", 1, 2, 1, 2), set(), morph)
    assert punct.action == "accept"


def test_rule_2_allows_punctuation_only(morph: MorphAnalyzer) -> None:
    op = ("insert", 1, 1, 1, 2)
    decision = decide_op(["Он", "что"], ["Он", ",", "что"], op, set(), morph)
    assert decision.action == "accept"
    assert decision.reason == "punctuation"


def test_punctuation_merge_is_accepted(morph: MorphAnalyzer) -> None:
    for old, new in [
        (["Кто", "-", "то"], ["Кто-то"]),
        (["кое", "-", "какие"], ["кое-какие"]),
        (["пол", "-", "лимона"], ["пол-лимона"]),
    ]:
        op = ("replace", 0, len(old), 0, 1)
        decision = decide_op(old, new, op, set(), morph)
        assert decision.action == "accept", old
        assert decision.repl == new
        assert decision.reason == "merge/split"


def test_rule_3_rejects_yo_e_only(morph: MorphAnalyzer) -> None:
    op = ("replace", 0, 1, 0, 1)
    decision = decide_op(["придёт"], ["придет"], op, set(), morph)
    assert decision.action == "reject"
    assert decision.reason == "yo/e only"


def test_rule_4_case_only_at_sentence_start(morph: MorphAnalyzer) -> None:
    start_op = ("replace", 0, 1, 0, 1)
    accepted = decide_op(["он", "сказал"], ["Он", "сказал"], start_op, set(), morph)
    assert accepted.action == "accept"
    assert accepted.repl == ["Он"]
    mid_op = ("replace", 1, 2, 1, 2)
    rejected = decide_op(
        ["он", "сказал"], ["он", "Сказал"], mid_op, set(), morph
    )
    assert rejected.action == "reject"
    assert rejected.reason == "case mid-sentence"


def test_rule_5_capitalized_mid_sentence_guard(morph: MorphAnalyzer) -> None:
    known_op = ("replace", 1, 2, 1, 2)
    known = decide_op(["Он", "Москва"], ["Он", "Москве"], known_op, set(), morph)
    assert known.action == "reject"
    assert known.reason == "capitalized mid-sentence"
    allowed = decide_op(["Он", "Малоко"], ["Он", "Молоко"], known_op, set(), morph)
    assert allowed.action == "accept"


def test_rule_6_unknown_to_known_1to1(morph: MorphAnalyzer) -> None:
    op = ("replace", 0, 1, 0, 1)
    decision = decide_op(["малоко"], ["молоко"], op, set(), morph)
    assert decision.action == "accept"
    assert decision.repl == ["молоко"]
    assert decision.reason == "unknown->known"


def test_rule_7_merge_split_known_words(morph: MorphAnalyzer) -> None:
    op = ("replace", 0, 1, 0, 2)
    decision = decide_op(["незнаю"], ["не", "знаю"], op, set(), morph)
    assert decision.action == "accept"
    assert decision.repl == ["не", "знаю"]
    assert decision.reason == "merge/split"


def test_rule_8_known_lexeme_swap_arbitrates(morph: MorphAnalyzer) -> None:
    op = ("replace", 0, 1, 0, 1)
    decision = decide_op(["кампания"], ["компания"], op, set(), morph)
    assert decision.action == "arbitrate"
    assert decision.type == "spell.lexeme"
    assert decision.alts == [["компания"]]


def test_rule_9_otherwise_reject(morph: MorphAnalyzer) -> None:
    op = ("replace", 0, 1, 0, 1)
    decision = decide_op(["привет"], ["дом"], op, set(), morph)
    assert decision.action == "reject"
    assert decision.reason == "no rule accepted"


def test_process_corrected_sentence_accepts_edit(morph: MorphAnalyzer) -> None:
    sent = Sentence(idx=0, text="Я малоко.", o_tokens=["Я", "малоко", "."])
    result = process_corrected_sentence(sent, "Я молоко.", morph)
    assert result.w_tokens == ["Я", "молоко", "."]
    assert len(result.edits_o) == 1
    edit = result.edits_o[0]
    assert (edit.start, edit.end, edit.repl, edit.type) == (
        1,
        2,
        ["молоко"],
        "spell",
    )
    assert edit.frame == FRAME_O
    assert result.spans == []


def test_process_corrected_sentence_accepts_punctuation_edits(
    morph: MorphAnalyzer,
) -> None:
    sent = Sentence(
        idx=0,
        text="Он съел пол - лимона.",
        o_tokens=["Он", "съел", "пол", "-", "лимона", "."],
    )
    result = process_corrected_sentence(
        sent, "Он съел пол-лимона.", morph
    )
    assert result.w_tokens == ["Он", "съел", "пол-лимона", "."]
    assert len(result.edits_o) == 1
    edit = result.edits_o[0]
    assert (edit.start, edit.end, edit.repl, edit.type) == (
        2,
        5,
        ["пол-лимона"],
        "spell",
    )

    comma = Sentence(idx=1, text="Он что.", o_tokens=["Он", "что", "."])
    result = process_corrected_sentence(comma, "Он, что.", morph)
    assert result.w_tokens == ["Он", ",", "что", "."]
    assert result.edits_o[0].repl == [","]


def test_process_corrected_sentence_arbitration_keeps_original(
    morph: MorphAnalyzer,
) -> None:
    sent = Sentence(idx=3, text="Он купил кампания.", o_tokens=["Он", "купил", "кампания", "."])
    result = process_corrected_sentence(sent, "Он купил компания.", morph)
    assert result.w_tokens == ["Он", "купил", "кампания", "."]
    assert result.edits_o == []
    assert len(result.spans) == 1
    span = result.spans[0]
    assert (span.sentence_idx, span.start, span.end) == (3, 2, 3)
    assert span.alts == [["компания"]]
    assert span.type == "spell.lexeme"


def test_correct_sentences_batches_sorted_then_restores_order(morph: MorphAnalyzer) -> None:
    sentences = [
        Sentence(idx=0, text="А б в г д.", o_tokens=["А", "б", "в", "г", "д", "."]),
        Sentence(idx=1, text="Я малоко.", o_tokens=["Я", "малоко", "."]),
        Sentence(idx=2, text="Он знает.", o_tokens=["Он", "знает", "."]),
    ]
    calls: list[list[str]] = []

    def stub(texts: list[str]) -> list[str]:
        calls.append(list(texts))
        return [text.replace("малоко", "молоко") for text in texts]

    results = correct_sentences(
        sentences, Config(batch_size=2), corrector=stub, morph=morph
    )
    assert [r.sentence_idx for r in results] == [0, 1, 2]
    assert results[1].w_tokens == ["Я", "молоко", "."]
    assert len(results[1].edits_o) == 1
    assert [len(batch) for batch in calls] == [2, 1]
    assert calls[0][0] == "Я малоко."
