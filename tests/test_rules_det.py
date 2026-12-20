from __future__ import annotations

import pytest
from pymorphy3 import MorphAnalyzer

from grammophone.config import Config
from grammophone.modules.context import SentenceCtx, StanzaData
from grammophone.modules.rules import caps, nn, tsya
from grammophone.modules.rules_registry import get_registry
from grammophone.modules.rules_stage import run_rules_stage
from grammophone.types import FRAME_W, Sentence


@pytest.fixture(scope="module")
def morph() -> MorphAnalyzer:
    return MorphAnalyzer()


def _ctx(
    tokens: list[str],
    morph: MorphAnalyzer,
    protected: set[int] | None = None,
    stanza: StanzaData | None = None,
) -> SentenceCtx:
    return SentenceCtx(
        sentence_idx=0,
        tokens=list(tokens),
        protected=protected or set(),
        morph_analyzer=morph,
        stanza=stanza,
    )


def test_registry_contains_det_rules() -> None:
    registry = get_registry()
    assert {
        "caps.sent_start",
        "tsya",
        "nn.short_participle",
    } <= set(registry)
    assert registry["caps.sent_start"].kind == "det"
    assert "pymorphy" in registry["nn.short_participle"].needs


# caps.sent_start: 3 positive / 3 negative
def test_caps_positive(morph: MorphAnalyzer) -> None:
    for tokens, expected in [
        (["привет", "мир"], "Привет"),
        (["ёжик", "бежит"], "Ёжик"),
        (["мама", "пришла"], "Мама"),
    ]:
        edits = caps.caps_sent_start(_ctx(tokens, morph))
        assert len(edits) == 1
        edit = edits[0]
        assert (edit.start, edit.end, edit.repl) == (0, 1, [expected])
        assert (edit.type, edit.source, edit.conf, edit.frame) == (
            "caps.sent_start",
            "rules:caps.sent_start",
            0.95,
            FRAME_W,
        )


def test_caps_negative(morph: MorphAnalyzer) -> None:
    assert caps.caps_sent_start(_ctx(["Привет", "мир"], morph)) == []
    assert caps.caps_sent_start(_ctx(["123", "привет"], morph)) == []
    assert caps.caps_sent_start(_ctx(["привет"], morph, protected={0})) == []
    assert caps.caps_sent_start(_ctx(["«", "привет"], morph)) == []


# nn.short_participle: 3 positive / 3 negative
def test_nn_short_positive(morph: MorphAnalyzer) -> None:
    for tokens, expected in [
        (["Он", "написанна"], "написана"),
        (["Работа", "сделанна"], "сделана"),
        (["Задача", "организованна"], "организована"),
    ]:
        edits = nn.nn_short_participle(_ctx(tokens, morph))
        assert len(edits) == 1, tokens
        edit = edits[0]
        assert (edit.start, edit.end, edit.repl) == (1, 2, [expected])
        assert (edit.type, edit.source, edit.conf) == (
            "nn.short_participle",
            "rules:nn.short_participle",
            0.85,
        )


def test_nn_short_negative(morph: MorphAnalyzer) -> None:
    assert nn.nn_short_participle(_ctx(["Она", "написана"], morph)) == []
    assert nn.nn_short_participle(_ctx(["Она", "длинна"], morph)) == []
    assert nn.nn_short_participle(_ctx(["Она", "странна"], morph)) == []
    assert (
        nn.nn_short_participle(
            _ctx(["Он", "написанна"], morph, protected={1})
        )
        == []
    )


# tsya: 3 positive / 3 negative + ambiguity
def test_tsya_positive(morph: MorphAnalyzer) -> None:
    inf_edits = tsya.tsya(_ctx(["Нужно", "учится"], morph))
    assert len(inf_edits) == 1
    assert (inf_edits[0].start, inf_edits[0].end, inf_edits[0].repl) == (
        1,
        2,
        ["учиться"],
    )
    assert inf_edits[0].ambiguous is False

    fin_edits = tsya.tsya(_ctx(["Он", "учиться"], morph))
    assert len(fin_edits) == 1
    assert fin_edits[0].repl == ["учится"]

    data_fin = StanzaData(
        upos=["PRON", "VERB"],
        lemma=["он", "учиться"],
        feats=[{}, {"VerbForm": "Fin"}],
        head=[1, -1],
        deprel=["nsubj", "root"],
    )
    data_inf_bad = StanzaData(
        upos=["PRON", "VERB"],
        lemma=["он", "учиться"],
        feats=[{}, {"VerbForm": "Inf"}],
        head=[1, -1],
        deprel=["nsubj", "parataxis"],
    )
    ctx = _ctx(["Он", "учиться"], morph, stanza=data_fin)
    ctx.reparse = lambda tokens: (
        data_fin if tokens[1] == "учится" else data_inf_bad
    )
    edits = tsya.tsya(ctx)
    assert len(edits) == 1
    assert edits[0].repl == ["учится"]
    assert edits[0].ambiguous is False
    assert edits[0].conf == 0.8


def test_tsya_negative(morph: MorphAnalyzer) -> None:
    assert tsya.tsya(_ctx(["Нужно", "учиться"], morph)) == []
    assert tsya.tsya(_ctx(["Мы", "учится"], morph)) == []
    assert tsya.tsya(_ctx(["Нужно", "учится"], morph, protected={1})) == []
    assert tsya.tsya(_ctx(["Мы", "учиться"], morph)) == []


def test_tsya_ambiguous_when_both_variants_valid(morph: MorphAnalyzer) -> None:
    data_fin = StanzaData(
        upos=["PRON", "PART", "VERB"],
        lemma=["он", "же", "учиться"],
        feats=[{}, {}, {"VerbForm": "Fin"}],
        head=[2, 2, -1],
        deprel=["nsubj", "advmod", "root"],
    )
    data_inf = StanzaData(
        upos=["PRON", "PART", "VERB"],
        lemma=["он", "же", "учиться"],
        feats=[{}, {}, {"VerbForm": "Inf"}],
        head=[2, 2, -1],
        deprel=["nsubj", "advmod", "root"],
    )
    ctx = _ctx(["Он", "же", "учится"], morph, stanza=data_fin)
    ctx.reparse = lambda tokens: (
        data_fin if tokens[2] == "учится" else data_inf
    )
    edits = tsya.tsya(ctx)
    assert len(edits) == 1
    assert edits[0].ambiguous is True
    assert edits[0].alts == [["учиться"]]
    assert edits[0].triggers == ["tsya"]


def test_tsya_stanza_none_valid_is_ambiguous(morph: MorphAnalyzer) -> None:
    data_bad = StanzaData(
        upos=["PRON", "PART", "VERB"],
        lemma=["он", "же", "учиться"],
        feats=[{}, {}, {"VerbForm": "Inf"}],
        head=[2, 2, -1],
        deprel=["nsubj", "advmod", "parataxis"],
    )
    ctx = _ctx(["Он", "же", "учится"], morph, stanza=data_bad)
    ctx.reparse = lambda tokens: data_bad
    edits = tsya.tsya(ctx)
    assert len(edits) == 1 and edits[0].ambiguous is True


def test_tsya_heuristic_overrides_stanza(morph: MorphAnalyzer) -> None:
    data_bad = StanzaData(
        upos=["ADV", "VERB"],
        lemma=["где", "говориться"],
        feats=[{}, {"VerbForm": "Inf"}],
        head=[1, -1],
        deprel=["advmod", "acl:relcl"],
    )
    ctx = _ctx(["где", "говориться"], morph, stanza=data_bad)
    ctx.reparse = lambda tokens: data_bad
    edits = tsya.tsya(ctx)
    assert len(edits) == 1
    assert edits[0].repl == ["говорится"]
    assert edits[0].ambiguous is False


def test_run_rules_stage_caps_and_tsya_without_stanza(
    monkeypatch, morph: MorphAnalyzer
) -> None:
    monkeypatch.setattr(
        "grammophone.modules.context.get_stanza_pipeline",
        lambda device="auto": None,
    )
    sentences = [
        Sentence(idx=0, text="привет", o_tokens=["привет"]),
        Sentence(
            idx=1,
            text="Нужно учится",
            o_tokens=["Нужно", "учится"],
        ),
    ]
    w_by = {s.idx: list(s.o_tokens) for s in sentences}
    result = run_rules_stage(sentences, w_by, Config(modules=("rules",)))
    assert [(e.start, e.end, e.repl) for e in result.edits_by_sentence[0]] == [
        (0, 1, ["Привет"])
    ]
    assert [(e.start, e.end, e.repl) for e in result.edits_by_sentence[1]] == [
        (1, 2, ["учиться"])
    ]
    disabled = run_rules_stage(
        sentences,
        w_by,
        Config(modules=("rules",), disabled=("caps.sent_start",)),
    )
    assert disabled.edits_by_sentence[0] == []
    assert len(disabled.edits_by_sentence[1]) == 1
