from __future__ import annotations

import json
from pathlib import Path

import pytest

from grammophone.evaluate import (
    compute_metrics,
    evaluate_files,
    evaluate_m2_sentences,
    format_report,
)
from grammophone.m2 import M2Sentence, write_m2
from grammophone.types import Edit, Sentence

TOKENS = ["Он", "сказал", "что", "придёт", "завтра", "."]


def _me(start: int, end: int, repl: list[str], slug: str) -> Edit:
    return Edit(start=start, end=end, repl=repl, type=slug, source="m2", conf=1.0)


def _sent(idx: int, edits: list[Edit]) -> M2Sentence:
    return M2Sentence(idx=idx, tokens=list(TOKENS), edits=edits)


def test_compute_metrics_values() -> None:
    m = compute_metrics(tp=1, fp=1, fn=1)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.f1 == pytest.approx(0.5)
    assert m.f05 == pytest.approx(0.5)
    zero = compute_metrics(0, 0, 0)
    assert zero.f1 == 0.0 and zero.f05 == 0.0


def test_f05_weights_precision() -> None:
    m = compute_metrics(tp=1, fp=1, fn=0)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(1.0)
    assert m.f05 == pytest.approx(0.625 / 1.125)
    assert m.f05 < m.f1


def test_overall_and_per_type() -> None:
    gold = [
        _sent(
            0,
            [
                _me(2, 2, [","], "punct.comma"),
                _me(3, 4, ["пришёл"], "spell"),
            ],
        )
    ]
    pred = [
        _sent(
            0,
            [
                _me(2, 2, [","], "punct.comma"),
                _me(4, 4, ["?"], "punct.comma"),
            ],
        )
    ]
    report = evaluate_m2_sentences(pred, gold)
    overall = report["overall"]
    assert overall["tp"] == 1
    assert overall["fp"] == 1
    assert overall["fn"] == 1
    assert overall["f1"] == pytest.approx(0.5)
    per_type = report["per_type"]
    assert set(per_type) == {"punct.comma", "spell"}
    assert per_type["punct.comma"]["tp"] == 1
    assert per_type["punct.comma"]["fp"] == 1
    assert per_type["spell"]["fn"] == 1


def test_type_ignored_for_matching() -> None:
    gold = [_sent(0, [_me(2, 2, [","], "punct.comma")])]
    pred = [_sent(0, [_me(2, 2, [","], "wrong_type")])]
    report = evaluate_m2_sentences(pred, gold)
    assert report["overall"]["tp"] == 1
    assert report["overall"]["f1"] == pytest.approx(1.0)


def test_grouped_and_split_edits_are_equivalent() -> None:
    tokens = ["Я", "ришился", "рбаоту", "."]
    gold = [
        M2Sentence(
            0,
            list(tokens),
            [_me(1, 3, ["решился", "работу"], "gold")],
        )
    ]
    pred = [
        M2Sentence(
            0,
            list(tokens),
            [
                _me(1, 2, ["решился"], "spell"),
                _me(2, 3, ["работу"], "spell"),
            ],
        )
    ]
    report = evaluate_m2_sentences(pred, gold)
    assert report["overall"]["tp"] == 2
    assert report["overall"]["fp"] == 0
    assert report["overall"]["fn"] == 0
    assert report["overall"]["f1"] == pytest.approx(1.0)
    assert report["per_type"]["spell"]["fp"] == 0


def test_yo_ye_variants_are_normalized() -> None:
    tokens = ["включеных", "модель", "."]
    gold = [M2Sentence(0, list(tokens), [_me(0, 1, ["включенных"], "single_double")])]
    pred = [M2Sentence(0, list(tokens), [_me(0, 1, ["включённых"], "spell")])]
    report = evaluate_m2_sentences(pred, gold)
    assert report["overall"]["tp"] == 1
    assert report["overall"]["fp"] == 0
    assert report["overall"]["fn"] == 0
    assert report["overall"]["f1"] == pytest.approx(1.0)


def test_adjacent_edits_keep_partial_match() -> None:
    tokens = ["Он", "пришол", "домой", "."]
    gold = [M2Sentence(0, list(tokens), [_me(1, 2, ["пришёл"], "spell")])]
    pred = [
        M2Sentence(
            0,
            list(tokens),
            [
                _me(0, 1, ["он"], "caps.sent_start"),
                _me(1, 2, ["пришёл"], "spell"),
            ],
        )
    ]
    report = evaluate_m2_sentences(pred, gold)
    assert report["overall"]["tp"] == 1
    assert report["overall"]["fp"] == 1
    assert report["overall"]["fn"] == 0


def test_per_source_from_debug_json(tmp_path: Path) -> None:
    gold = [_sent(0, [_me(2, 2, [","], "punct.comma")])]
    pred = [_sent(0, [_me(2, 2, [","], "punct.comma")])]
    debug = tmp_path / "debug.json"
    debug.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "sent_idx": 0,
                        "start": 2,
                        "end": 2,
                        "repl": [","],
                        "source": "punct",
                        "status": "accepted",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report = evaluate_m2_sentences(pred, gold, debug)
    assert report["per_source"]["punct"]["tp"] == 1
    assert report["per_source"]["punct"]["precision"] == pytest.approx(1.0)


def test_evaluate_files_and_report(tmp_path: Path) -> None:
    sentence = Sentence(idx=0, text=" ".join(TOKENS), o_tokens=list(TOKENS))
    pred_path = tmp_path / "pred.m2"
    gold_path = tmp_path / "gold.m2"
    write_m2(
        pred_path,
        [sentence],
        {0: [Edit(2, 2, [","], "punct.comma", "punct", 0.9)]},
    )
    write_m2(
        gold_path,
        [sentence],
        {0: [Edit(2, 2, [","], "punct.comma", "gold", 1.0)]},
    )
    report = evaluate_files(pred_path, gold_path)
    assert report["overall"]["f1"] == pytest.approx(1.0)
    text = format_report(report)
    assert "Overall:" in text
    assert "Per type:" in text
    assert "punct.comma" in text
    assert "Per source:" in text
