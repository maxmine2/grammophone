from __future__ import annotations

import pytest
from pymorphy3 import MorphAnalyzer

from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules import nn, pairs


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


# nn.generic: 3 positive / 3 negative
def test_nn_generic_positive(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("длинна", "длина"),
        ("странна", "страна"),
        ("уверенна", "уверена"),
    ]:
        edits = nn.nn_generic(_ctx([token], morph))
        assert len(edits) == 1, token
        edit = edits[0]
        assert (edit.start, edit.end, edit.repl) == (0, 1, [expected])
        assert (edit.type, edit.source, edit.ambiguous) == (
            "nn.generic",
            "rules:nn.generic",
            True,
        )
        assert edit.alts == [[expected]]
        assert edit.triggers == ["nn"]


def test_nn_generic_negative(morph: MorphAnalyzer) -> None:
    assert nn.nn_generic(_ctx(["страна"], morph)) == []
    assert nn.nn_generic(_ctx(["ветреный"], morph)) == []
    assert nn.nn_generic(_ctx(["длинна"], morph, protected={0})) == []
    assert nn.nn_generic(_ctx(["красная"], morph)) == []


# pairs: conj_split / conj_fused
def test_pairs_split_positive(morph: MorphAnalyzer) -> None:
    for token, expected in [
        ("тоже", ["то", "же"]),
        ("также", ["так", "же"]),
        ("зато", ["за", "то"]),
    ]:
        edits = pairs.pair_split(_ctx([token], morph))
        assert len(edits) == 1
        assert edits[0].repl == expected
        assert edits[0].type == "conj_split"
        assert edits[0].ambiguous is True
        assert edits[0].triggers == ["pairs"]


def test_pairs_split_negative(morph: MorphAnalyzer) -> None:
    assert pairs.pair_split(_ctx(["тот"], morph)) == []
    assert pairs.pair_split(_ctx(["то", "же"], morph)) == []
    assert pairs.pair_split(_ctx(["тоже"], morph, protected={0})) == []


def test_pairs_fused_positive(morph: MorphAnalyzer) -> None:
    for tokens, expected in [
        (["Он", "то", "же"], "тоже"),
        (["что", "бы"], "чтобы"),
        (["по", "этому"], "поэтому"),
    ]:
        edits = pairs.pair_fused(_ctx(tokens, morph))
        assert len(edits) == 1, tokens
        edit = edits[0]
        assert edit.repl == [expected]
        assert edit.start == len(tokens) - 2 and edit.end == len(tokens)
        assert edit.type == "conj_fused"
        assert edit.ambiguous is True
        assert edit.alts == [[expected]]
        assert edit.triggers == ["pairs"]


def test_pairs_fused_negative(morph: MorphAnalyzer) -> None:
    assert pairs.pair_fused(_ctx(["тоже"], morph)) == []
    assert pairs.pair_fused(_ctx(["то", "что"], morph)) == []
    assert pairs.pair_fused(_ctx(["то", "же"], morph, protected={1})) == []
