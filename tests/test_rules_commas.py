from __future__ import annotations

import pytest
from pymorphy3 import MorphAnalyzer

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules import commas
from grammophone.modules.rules_registry import get_registry


@pytest.fixture(scope="module")
def morph() -> MorphAnalyzer:
    return MorphAnalyzer()


def _ctx(tokens, morph, protected=None):
    return SentenceCtx(
        sentence_idx=0,
        tokens=list(tokens),
        protected=protected or set(),
        morph_analyzer=morph,
    )


def _insertions(edits):
    return [(e.start, e.end, e.repl, e.type) for e in edits]


def test_comma_rules_registered() -> None:
    expected = {
        "comma.subordinate",
        "comma.intro",
        "comma.coord",
        "comma.gerund",
        "comma.dangling",
    }
    assert expected <= set(get_registry())


def test_comma_subordinate_positive_and_negative(morph: MorphAnalyzer) -> None:
    edits = commas.comma_subordinate(
        _ctx(["Он", "сказал", "что", "придёт"], morph)
    )
    assert _insertions(edits) == [(2, 2, [","], "comma.subordinate")]
    edits = commas.comma_subordinate(
        _ctx(["Я", "знаю", "потому", "что", "он", "пришёл"], morph)
    )
    assert _insertions(edits) == [(2, 2, [","], "comma.subordinate")]
    assert commas.comma_subordinate(_ctx(["что", "он", "сказал"], morph)) == []
    assert (
        commas.comma_subordinate(
            _ctx(["Он", "сказал", ",", "что", "придёт"], morph)
        )
        == []
    )
    assert (
        commas.comma_subordinate(
            _ctx(["Он", "сказал", "и", "что", "придёт"], morph)
        )
        == []
    )
    assert (
        commas.comma_subordinate(
            _ctx(["Он", "сказал", "что", "придёт"], morph, protected={2})
        )
        == []
    )


def test_comma_intro_positive_and_negative(morph: MorphAnalyzer) -> None:
    edits = commas.comma_intro(_ctx(["Конечно", "он", "придёт"], morph))
    assert _insertions(edits) == [(1, 1, [","], "comma.intro")]
    edits = commas.comma_intro(_ctx(["Он", "конечно", "придёт"], morph))
    assert _insertions(edits) == [
        (1, 1, [","], "comma.intro"),
        (2, 2, [","], "comma.intro"),
    ]
    edits = commas.comma_intro(
        _ctx(["К", "сожалению", "он", "ушёл"], morph)
    )
    assert _insertions(edits) == [(2, 2, [","], "comma.intro")]
    assert (
        commas.comma_intro(
            _ctx(["Он", ",", "конечно", ",", "придёт"], morph)
        )
        == []
    )
    assert commas.comma_intro(_ctx(["Конечно", "."], morph)) == []
    assert (
        commas.comma_intro(_ctx(["Конечно", "он"], morph, protected={0}))
        == []
    )


def test_comma_coord_positive_and_negative(morph: MorphAnalyzer) -> None:
    edits = commas.comma_coord(
        _ctx(["Он", "пришёл", "а", "она", "ушла"], morph)
    )
    assert _insertions(edits) == [(2, 2, [","], "comma.coord")]
    edits = commas.comma_coord(
        _ctx(["Он", "не", "пел", "но", "плясал"], morph)
    )
    assert _insertions(edits) == [(3, 3, [","], "comma.coord")]
    assert (
        commas.comma_coord(_ctx(["Он", "купил", "яблоки", "а", "груши"], morph))
        == []
    )
    assert commas.comma_coord(_ctx(["а", "он", "пришёл"], morph)) == []
    assert (
        commas.comma_coord(
            _ctx(["Он", "пришёл", ",", "а", "она", "ушла"], morph)
        )
        == []
    )


def test_comma_gerund_positive_and_negative(morph: MorphAnalyzer) -> None:
    edits = commas.comma_gerund(_ctx(["Он", "улыбаясь", "вошёл"], morph))
    assert _insertions(edits) == [
        (1, 1, [","], "comma.gerund"),
        (2, 2, [","], "comma.gerund"),
    ]
    edits = commas.comma_gerund(_ctx(["Он", "вошёл", "улыбаясь"], morph))
    assert _insertions(edits) == [(2, 2, [","], "comma.gerund")]
    edits = commas.comma_gerund(_ctx(["Улыбаясь", "он", "вошёл"], morph))
    assert _insertions(edits) == [(1, 1, [","], "comma.gerund")]
    assert (
        commas.comma_gerund(_ctx(["Он", "читая", "книгу", "сидел"], morph))
        == []
    )
    assert (
        commas.comma_gerund(
            _ctx(["Он", ",", "улыбаясь", ",", "вошёл"], morph)
        )
        == []
    )
    assert commas.comma_gerund(_ctx(["Он", "ушёл", "спустя", "год"], morph)) == []


def test_comma_dangling_positive_and_negative(morph: MorphAnalyzer) -> None:
    edits = commas.comma_dangling(_ctx(["Он", "был", "в", ",", "доме"], morph))
    assert [(e.start, e.end, e.repl, e.type) for e in edits] == [
        (3, 4, [], "comma.dangling")
    ]
    assert commas.comma_dangling(_ctx(["Он", "был", "в", "доме"], morph)) == []
    assert commas.comma_dangling(_ctx(["Он", ",", "пришёл"], morph)) == []
    assert (
        commas.comma_dangling(
            _ctx(["Он", "был", "в", ",", "доме"], morph, protected={3})
        )
        == []
    )
