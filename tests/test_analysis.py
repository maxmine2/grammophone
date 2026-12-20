from __future__ import annotations

import json
from pathlib import Path

from grammophone.analysis import (
    analyze_m2,
    evaluate_markdown,
    render_check_examples_markdown,
    run_stats_markdown,
    summary_markdown,
)
from grammophone.m2 import parse_m2


def _m2(*sentences: tuple[str, list[str]]) -> list:
    blocks = []
    for tokens, edits in sentences:
        lines = ["S " + tokens]
        lines.extend(edits)
        blocks.append("\n".join(lines))
    return parse_m2("\n\n".join(blocks) + "\n\n")


GOLD = _m2(
    ("Он пришол домой .", ["A 1 2|||spell|||пришёл|||REQUIRED|||-NONE-|||0"]),
    ("Он сказал что придёт .", ["A 2 2|||punct.comma|||,|||REQUIRED|||-NONE-|||0"]),
)
PRED = _m2(
    (
        "Он пришол домой .",
        [
            "A 0 1|||caps|||он|||REQUIRED|||-NONE-|||0",
            "A 1 2|||spell|||пришёл|||REQUIRED|||-NONE-|||0",
        ],
    ),
    ("Он сказал что придёт .", []),
)


def test_analyze_m2_reports_f1_and_common_failures() -> None:
    summary = analyze_m2(PRED, GOLD)
    overall = summary["overall"]
    assert overall["tp"] == 1 and overall["fp"] == 1 and overall["fn"] == 1
    assert overall["f1"] == 0.5
    assert summary["failed_sentences"] == 2
    assert summary["top_false_negatives"][0]["slug"] == "punct.comma"
    assert summary["top_false_positives"][0]["pattern"] == "Он → он"
    fixes = " ".join(summary["quick_fixes"])
    assert "punct.comma" in fixes and "caps" in fixes
    markdown = summary_markdown(summary)
    assert "F1" in markdown and "Most common missed" in markdown


def test_evaluate_markdown_reads_m2_files(tmp_path: Path) -> None:
    pred_path = tmp_path / "pred.m2"
    gold_path = tmp_path / "gold.m2"
    pred_path.write_text(
        "S Он пришол домой .\nA 1 2|||spell|||пришёл|||REQUIRED|||-NONE-|||0\n\n",
        encoding="utf-8",
    )
    gold_path.write_text(
        "S Он пришол домой .\nA 1 2|||spell|||пришёл|||REQUIRED|||-NONE-|||0\n\n",
        encoding="utf-8",
    )
    markdown = evaluate_markdown(pred_path, gold_path)
    assert "1.0000" in markdown
    assert "No residual edit failures" in markdown


def test_run_stats_markdown_uses_debug_json(tmp_path: Path) -> None:
    debug = tmp_path / "debug.json"
    debug.write_text(
        json.dumps(
            {
                "edits": {
                    "0": [
                        {"type": "spell", "source": "spelling"},
                        {"type": "punct.comma", "source": "punct"},
                    ]
                },
                "candidates": [
                    {"status": "accepted", "reason": "sage"},
                    {"status": "rejected", "reason": "low-conf"},
                ],
                "llm_cost_usd": 0.0123,
            }
        ),
        encoding="utf-8",
    )
    markdown = run_stats_markdown(debug)
    assert "F1 is not available" in markdown
    assert "punct.comma" in markdown
    assert "low-conf" in markdown
    assert "$0.012300" in markdown


def test_render_check_examples_markdown_contains_data() -> None:
    payload = {
        "all_cleared": False,
        "pairs_cleared": 0,
        "pairs_total": 1,
        "sentences_exact": 0,
        "sentences_total": 1,
        "failed_sentences": 1,
        "residual_edits": 1,
        "overall": {
            "tp": 0,
            "fp": 0,
            "fn": 1,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "f05": 0.0,
        },
        "per_type": {
            "spell": {
                "tp": 0,
                "fp": 0,
                "fn": 1,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "f05": 0.0,
            }
        },
        "top_false_negatives": [
            {"pattern": "пришол → пришёл", "slug": "spell", "count": 1}
        ],
        "top_false_positives": [],
        "sample_failures": [
            {
                "pair": "demo",
                "sent_idx": 0,
                "expected": "Он пришёл.",
                "actual": "Он пришол.",
                "missed": ["пришол → пришёл"],
                "extra": [],
            }
        ],
        "quick_fixes": ["Missed gold edits by slug: spell=1."],
        "pairs": [
            {
                "name": "demo",
                "cleared": False,
                "sentences": 1,
                "exact": 0,
                "failed_sentences": 1,
                "f1": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "tp": 0,
                "fp": 0,
                "fn": 1,
                "note": "",
                "error": "",
            }
        ],
    }
    markdown = render_check_examples_markdown(payload)
    assert "All-data evaluation" in markdown
    assert "F1" in markdown
    assert "demo" in markdown
    assert "пришол → пришёл" in markdown
    assert "Quick fixes" in markdown
    assert "Missed gold edits" in markdown
