from __future__ import annotations

import logging

import pytest
from pymorphy3 import MorphAnalyzer

from grammophone.config import Config
from grammophone.modules import context
from grammophone.modules.context import (
    SentenceCtx,
    StanzaData,
    build_contexts,
    parse_feats,
    parse_token_lists,
)
from grammophone.textproc import preprocess


class _Word:
    def __init__(self, upos, lemma, feats, head, deprel):
        self.upos = upos
        self.lemma = lemma
        self.feats = feats
        self.head = head
        self.deprel = deprel


class _Sent:
    def __init__(self, words):
        self.words = words


class _Doc:
    def __init__(self, sentences):
        self.sentences = sentences


class _FakePipeline:
    def __init__(self, word_override=None):
        self.calls = 0
        self.word_override = word_override

    def __call__(self, token_lists):
        self.calls += 1
        sentences = []
        for tokens in token_lists:
            if self.word_override is not None:
                words = self.word_override(tokens)
                sentences.append(_Sent(words))
                continue
            words = []
            for idx in range(len(tokens)):
                head = 0 if idx == 0 else 1
                deprel = "root" if idx == 0 else "dep"
                feats = "Case=Nom|Gender=Masc" if idx == 0 else "Number=Sing"
                words.append(_Word("NOUN", "лемма", feats, head, deprel))
            sentences.append(_Sent(words))
        return _Doc(sentences)


def test_parse_feats_string_and_dict() -> None:
    assert parse_feats("Case=Nom|Number=Sing") == {
        "Case": "Nom",
        "Number": "Sing",
    }
    assert parse_feats({"Tense": "Past"}) == {"Tense": "Past"}
    assert parse_feats(None) == {}


def test_parse_token_lists_maps_heads_and_verifies(monkeypatch, caplog) -> None:
    def override(tokens):
        words = [_Word("NOUN", "x", {"Case": "Nom"}, 0, "root")]
        words.extend(
            _Word("NOUN", "y", {"Number": "Sing"}, 1, "dep")
            for _ in tokens[1:]
        )
        return words

    fake = _FakePipeline(word_override=override)
    monkeypatch.setattr(context, "get_stanza_pipeline", lambda device="auto": fake)
    with caplog.at_level(logging.INFO):
        parsed = parse_token_lists([["Он", "идёт", "."]])
    assert len(parsed) == 1
    data = parsed[0]
    assert data is not None
    assert data.head == [-1, 0, 0]
    assert data.deprel == ["root", "dep", "dep"]
    assert data.children(0) == [1, 2]
    assert data.children(0, "dep") == [1, 2]
    assert any("STANZA verify" in r.message for r in caplog.records)
    assert any("Case" in r.message for r in caplog.records)


def test_parse_token_lists_word_mismatch_sets_none(monkeypatch, caplog) -> None:
    fake = _FakePipeline(
        word_override=lambda tokens: [_Word("NOUN", "x", {}, 0, "root")]
    )
    monkeypatch.setattr(context, "get_stanza_pipeline", lambda device="auto": fake)
    with caplog.at_level(logging.WARNING):
        parsed = parse_token_lists([["Он", "идёт"]])
    assert parsed == [None]
    assert any("word count mismatch" in r.message for r in caplog.records)


def test_parse_token_lists_sentence_count_mismatch(monkeypatch) -> None:
    class WrongDoc:
        sentences = []

    monkeypatch.setattr(
        context, "get_stanza_pipeline", lambda device="auto": lambda x: WrongDoc()
    )
    assert parse_token_lists([["Он"], ["Она"]]) == [None, None]


def test_parse_token_lists_stanza_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(context, "get_stanza_pipeline", lambda device="auto": None)
    assert parse_token_lists([["Он"]]) == [None]


def test_build_contexts_and_morph_cache(monkeypatch) -> None:
    fake = _FakePipeline()
    monkeypatch.setattr(context, "get_stanza_pipeline", lambda device="auto": fake)
    sentences = preprocess("Он идёт.\nОна https://example.com идёт\n")
    w_by = {s.idx: list(s.o_tokens) for s in sentences}
    morph = MorphAnalyzer()
    contexts = build_contexts(sentences, w_by, Config(batch_size=1), morph=morph)
    assert set(contexts) == {0, 1}
    first = contexts[0]
    assert first.tokens == ["Он", "идёт", "."]
    assert first.protected == set()
    assert first.stanza is not None
    assert first.stanza.head[0] == -1
    second = contexts[1]
    assert any(i in second.protected for i in second.protected)
    assert "https" in [second.tokens[i] for i in second.protected]
    parses_a = first.morph(0)
    parses_b = first.morph(0)
    assert parses_a is parses_b
    assert fake.calls == 2


def test_sentence_ctx_reparse_uses_stanza(monkeypatch) -> None:
    fake = _FakePipeline()
    monkeypatch.setattr(context, "get_stanza_pipeline", lambda device="auto": fake)
    ctx = SentenceCtx(
        sentence_idx=0,
        tokens=["Он"],
        protected=set(),
        morph_analyzer=MorphAnalyzer(),
    )
    reparsed = ctx.reparse(["Она"])
    assert reparsed is not None and len(reparsed.upos) == 1


def test_stanza_data_children() -> None:
    data = StanzaData(
        upos=["VERB", "NOUN", "NOUN"],
        lemma=["делать", "он", "она"],
        feats=[{}, {}, {}],
        head=[-1, 0, 0],
        deprel=["root", "nsubj", "obj"],
    )
    assert data.children(0) == [1, 2]
    assert data.children(0, "nsubj") == [1]
    assert data.children(1) == []
