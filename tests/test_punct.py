from __future__ import annotations

import logging
from pathlib import Path

import pytest

from grammophone.config import Config
from grammophone.modules import punct
from grammophone.modules.punct_model import _build_model_inputs
from grammophone.pipeline import run_pipeline
from grammophone.textproc import preprocess
from grammophone.types import FRAME_O, FRAME_W, Sentence


def _words(w_tokens: list[str]) -> list[str]:
    return [t for t in w_tokens if punct.is_word_token(t)]


def test_insertion_empty_gap() -> None:
    w = ["Он", "сказал", "что", "придёт"]
    preds = [("O", 0.0), (",", 0.9), ("O", 0.0), ("O", 0.0)]
    edits, candidates = punct.generate_punct_edits(0, w, preds, Config())
    assert len(edits) == 1
    edit = edits[0]
    assert (edit.start, edit.end, edit.repl) == (2, 2, [","])
    assert (edit.type, edit.source, edit.frame, edit.conf) == (
        "punct.comma",
        "punct",
        FRAME_W,
        0.9,
    )
    assert any(c["status"] == "accepted" for c in candidates)


def test_insertion_below_threshold() -> None:
    w = ["Он", "сказал", "что"]
    preds = [("O", 0.0), (",", 0.59), ("O", 0.0)]
    edits, candidates = punct.generate_punct_edits(0, w, preds, Config())
    assert edits == []
    assert candidates[0]["status"] == "rejected"
    assert candidates[0]["reason"] == "below-t-ins"


def test_deletion_single_enabled_punct() -> None:
    w = ["Он", ",", "сказал", "что"]
    preds = [("O", 0.9), ("O", 0.0), ("O", 0.0)]
    edits, _ = punct.generate_punct_edits(0, w, preds, Config())
    assert len(edits) == 1
    edit = edits[0]
    assert (edit.start, edit.end, edit.repl) == (1, 2, [])
    assert edit.type == "punct.comma"
    assert edit.conf == 0.9


def test_deletion_below_threshold() -> None:
    w = ["Он", ",", "сказал", "что"]
    preds = [("O", 0.84), ("O", 0.0), ("O", 0.0)]
    edits, candidates = punct.generate_punct_edits(0, w, preds, Config())
    assert edits == []
    assert candidates[0]["reason"] == "below-t-del"


def test_replacement_needs_enabled_label() -> None:
    w = ["Он", ",", "сказал", "что"]
    preds = [(":", 0.9), ("O", 0.0), ("O", 0.0)]
    edits, _ = punct.generate_punct_edits(
        0, w, preds, Config(punct_labels=(",", ":"))
    )
    assert len(edits) == 1
    edit = edits[0]
    assert (edit.start, edit.end, edit.repl) == (1, 2, [":"])
    assert edit.type == "punct.colon"
    assert edit.conf == 0.9


def test_bracket_gap_skipped() -> None:
    w = ["Он", "(", "сказал", ")", "что"]
    preds = [(",", 0.99), (",", 0.99), (",", 0.99)]
    edits, _ = punct.generate_punct_edits(
        0, w, preds, Config(punct_labels=(",",))
    )
    assert edits == []


def test_last_gap_skipped_by_default() -> None:
    w = ["Он", "сказал"]
    preds = [("O", 0.0), (",", 0.99)]
    edits, _ = punct.generate_punct_edits(
        0, w, preds, Config(punct_labels=(",",))
    )
    assert edits == []


def test_last_gap_enabled_with_dot_label() -> None:
    w = ["Он", "сказал"]
    preds = [("O", 0.0), (".", 0.99)]
    edits, _ = punct.generate_punct_edits(
        0, w, preds, Config(punct_labels=(",", "."))
    )
    assert len(edits) == 1
    edit = edits[0]
    assert (edit.start, edit.end, edit.repl) == (2, 2, ["."])
    assert edit.type == "punct.terminal"


def test_multi_token_gap_skipped() -> None:
    w = ["Он", ",", ".", "сказал"]
    preds = [(",", 0.99), ("O", 0.0)]
    edits, _ = punct.generate_punct_edits(0, w, preds, Config())
    assert edits == []


def test_single_gap_not_enabled_skipped() -> None:
    w = ["Он", ";", "сказал"]
    preds = [("O", 0.99), ("O", 0.0)]
    edits, _ = punct.generate_punct_edits(
        0, w, preds, Config(punct_labels=(",",))
    )
    assert edits == []


def test_disabled_predicted_label_skipped() -> None:
    w = ["Он", "сказал", "что"]
    preds = [("O", 0.0), (":", 0.99), ("O", 0.0)]
    edits, _ = punct.generate_punct_edits(
        0, w, preds, Config(punct_labels=(",",))
    )
    assert edits == []


class _FakeEncoding(dict):
    def __init__(self, data, word_ids):
        super().__init__(data)
        self._word_ids = word_ids

    def word_ids(self, batch_index=0):
        return self._word_ids


class _FakeTokenizer:
    def __init__(self):
        self.splits = {"пришёл": ["при", "шёл"]}

    def __call__(self, batch, **kwargs):
        tokens = batch[0]
        ids = [0]
        word_ids = [None]
        next_id = 1
        for index, token in enumerate(tokens):
            for _piece in self.splits.get(token, [token]):
                ids.append(next_id)
                next_id += 1
                word_ids.append(index)
        ids.append(2)
        word_ids.append(None)
        return _FakeEncoding(
            {"input_ids": [ids], "attention_mask": [[1] * len(ids)]},
            word_ids,
        )


def test_build_model_inputs_uses_first_subtoken_positions() -> None:
    encoded = _build_model_inputs(_FakeTokenizer(), ["Он", "пришёл"], 128)
    assert len(encoded["input_ids"]) == 5
    assert encoded["attention_mask"] == [1, 1, 1, 1, 1]
    assert encoded["word_positions"] == [1, 2]


def test_build_model_inputs_abstains_when_overlength() -> None:
    encoded = _build_model_inputs(_FakeTokenizer(), ["Он", "пришёл"], 4)
    assert encoded["word_positions"] == [None, None]


def test_side_label_uses_base_mark() -> None:
    w = ["Он", "сказал", "что"]
    preds = [("O", 0.0), (",@before_close", 0.9), ("O", 0.0)]
    edits, _ = punct.generate_punct_edits(0, w, preds, Config())
    assert len(edits) == 1
    assert edits[0].repl == [","]
    assert (edits[0].start, edits[0].end) == (2, 2)


class _StubPunct:
    def __init__(self, on_word: str = "сказал", label: str = ",", conf: float = 0.9):
        self.on_word = on_word
        self.label = label
        self.conf = conf
        self.released = False

    def predict(self, words: list[list[str]]) -> list[list[tuple[str, float]]]:
        result = []
        for sentence_words in words:
            row = []
            for word in sentence_words:
                if word == self.on_word:
                    row.append((self.label, self.conf))
                else:
                    row.append(("O", 0.0))
            result.append(row)
        return result

    def release(self) -> None:
        self.released = True


def test_run_punct_stage_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    sentence = Sentence(
        idx=0,
        text="Он сказал что придёт.",
        o_tokens=["Он", "сказал", "что", "придёт", "."],
    )
    stub = _StubPunct()
    monkeypatch.setattr("grammophone.modules.punct.get_model", lambda config: stub)
    result = punct.run_punct_stage(
        [sentence], {0: list(sentence.o_tokens)}, Config()
    )
    edits = result.edits_by_sentence[0]
    assert len(edits) == 1
    assert (edits[0].start, edits[0].end, edits[0].repl) == (2, 2, [","])
    assert stub.released is True


def test_run_punct_stage_fail_soft(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    class Broken:
        def predict(self, words):
            raise RuntimeError("boom")

    sentence = Sentence(idx=0, text="Он сказал.", o_tokens=["Он", "сказал", "."])
    monkeypatch.setattr("grammophone.modules.punct.get_model", lambda config: Broken())
    with caplog.at_level(logging.WARNING):
        result = punct.run_punct_stage(
            [sentence], {0: list(sentence.o_tokens)}, Config()
        )
    assert result.edits_by_sentence[0] == []
    assert any("punct module skipped" in r.message for r in caplog.records)


def test_pipeline_maps_punct_w_edit_through_sage_alignment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "grammophone.modules.spelling.sage_correct",
        lambda texts: [t.replace("незнаю", "не знаю") for t in texts],
    )
    monkeypatch.setattr(
        "grammophone.modules.punct.get_model",
        lambda config: _StubPunct(on_word="знаю", label=",", conf=0.95),
    )
    inp = tmp_path / "in.txt"
    inp.write_text("Я незнаю что делать\n", encoding="utf-8")
    out = tmp_path / "out.m2"
    config = Config(modules=("spelling", "punct"), llm_backend="none")
    result = run_pipeline(inp, out, config)
    edits = result.edits_by_sentence[0]
    punct_edits = [e for e in edits if e.source == "punct"]
    sage_edits = [e for e in edits if e.source == "sage"]
    assert len(punct_edits) == 1
    assert (punct_edits[0].start, punct_edits[0].end, punct_edits[0].repl) == (
        2,
        2,
        [","],
    )
    assert punct_edits[0].frame == FRAME_O
    assert len(sage_edits) == 1
    assert (sage_edits[0].start, sage_edits[0].end, sage_edits[0].repl) == (
        1,
        2,
        ["не", "знаю"],
    )
