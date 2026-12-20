from __future__ import annotations

import json
from pathlib import Path

from grammophone.cli import main
from grammophone.colab_helpers import (
    build_run_command,
    doctor_table,
    eval_markdown,
)
from grammophone.m2 import format_m2
from grammophone.types import Edit, Sentence


def test_report_cli_creates_html_with_diff_counts_and_candidates(
    tmp_path: Path, capsys
) -> None:
    input_path = tmp_path / "in.txt"
    input_path.write_text("Он сказал что придёт завтра.\n", encoding="utf-8")
    debug = {
        "version": "1.0.0",
        "llm_cost_usd": 0.012345,
        "sentences": [],
        "edits": {
            "0": [
                {
                    "start": 2,
                    "end": 2,
                    "repl": [","],
                    "type": "punct.comma",
                    "source": "punct",
                    "conf": 0.9,
                    "frame": "O",
                },
                {
                    "start": 3,
                    "end": 4,
                    "repl": ["приедет"],
                    "type": "spell",
                    "source": "sage",
                    "conf": 1.0,
                    "frame": "O",
                },
            ]
        },
        "candidates": [
            {
                "sent_idx": 0,
                "start": 2,
                "end": 2,
                "repl": [","],
                "source": "punct",
                "slug": "punct.comma",
                "conf": 0.9,
                "status": "accepted",
                "reason": "insert-punct",
            },
            {
                "sent_idx": 0,
                "start": 1,
                "end": 2,
                "repl": ["a"],
                "source": "rules:agree.adj_noun",
                "slug": "agree.adj_noun",
                "conf": 0.5,
                "status": "arbitrated-no",
                "reason": "llm-keep",
            },
            {
                "sent_idx": 0,
                "start": 3,
                "end": 4,
                "repl": ["b"],
                "source": "punct",
                "slug": "punct.comma",
                "conf": 0.4,
                "status": "rejected",
                "reason": "below-t-ins",
            },
        ],
    }
    debug_path = tmp_path / "debug.json"
    debug_path.write_text(json.dumps(debug, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "report.html"
    code = main(
        [
            "report",
            "--debug-json",
            str(debug_path),
            "--input",
            str(input_path),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    captured = capsys.readouterr().out
    assert "LLM cost: $0.012345" in captured
    html_text = out.read_text(encoding="utf-8")
    assert "LLM cost: $0.012345" in html_text
    assert "<del>" in html_text and "<ins>" in html_text
    assert "punct.comma" in html_text
    assert "Final edits by source" in html_text
    assert "arbitrated-no" in html_text
    assert "below-t-ins" in html_text


def test_report_cli_invalid_debug_returns_error(tmp_path: Path, capsys) -> None:
    code = main(
        [
            "report",
            "--debug-json",
            str(tmp_path / "missing.json"),
            "--input",
            str(tmp_path / "in.txt"),
            "--out",
            str(tmp_path / "r.html"),
        ]
    )
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_colab_helpers_build_command_and_tables() -> None:
    command = build_run_command(
        "input.txt",
        llm_backend="none",
        budget_usd=0.01,
        modules="spelling,rules",
        disable="caps.sent_start",
        t_ins=0.7,
        t_del=0.9,
        t_rep=0.95,
    )
    assert command[0] == "grammophone"
    assert "--format" in command and "both" in command
    assert "--llm-backend" in command and "none" in command
    assert "--debug-json" in command and "debug.json" in command
    assert "--disable" in command and "caps.sent_start" in command
    assert "--t-ins" in command and "0.7" in command

    multi_command = build_run_command(["a.txt", "b.txt"], out_m2="out_dir")
    assert multi_command[:4] == ["grammophone", "a.txt", "b.txt", "-o"]
    assert multi_command[4] == "out_dir"

    table = doctor_table(
        "[PASS] versions: python=3.10\n[FAIL] llm openrouter: not configured\n"
    )
    assert "| versions | PASS |" in table
    assert "| llm openrouter | FAIL | not configured |" in table


def test_eval_markdown_outputs_tables(tmp_path: Path) -> None:
    sentence = Sentence(
        idx=0,
        text="Он сказал что придёт завтра .",
        o_tokens=["Он", "сказал", "что", "придёт", "завтра", "."],
    )
    pred = tmp_path / "pred.m2"
    gold = tmp_path / "gold.m2"
    edits = {0: [Edit(2, 2, [","], "punct.comma", "punct", 0.9)]}
    format_text = format_m2([sentence], edits)
    pred.write_text(format_text, encoding="utf-8")
    gold.write_text(format_text, encoding="utf-8")
    markdown = eval_markdown(str(pred), str(gold))
    assert "### Overall" in markdown
    assert "### Per slug" in markdown
    assert "| punct.comma |" in markdown
    assert "1.0000" in markdown
