"""HTML report generation from debug JSON and input text."""

from __future__ import annotations

import argparse
import difflib
import html
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from grammophone.m2 import apply_edits
from grammophone.textproc import preprocess, read_text
from grammophone.types import FRAME_O, Edit

_CSS = """
body { font-family: system-ui, sans-serif; margin: 2rem; color: #1f2328; }
h1, h2 { margin-top: 1.5rem; }
.cost { font-weight: 600; padding: .5rem; background: #eef4ff; }
.sentence { border: 1px solid #d0d7de; border-radius: 8px; padding: .75rem 1rem; margin: 1rem 0; }
.before, .after { margin: .25rem 0; }
del { background: #ffd7d7; color: #8b0000; text-decoration: line-through; }
ins { background: #d7f5dd; color: #0b5d1e; text-decoration: underline; }
table { border-collapse: collapse; margin: .5rem 0 1.5rem; }
th, td { border: 1px solid #d0d7de; padding: .25rem .5rem; text-align: left; vertical-align: top; }
th { background: #f6f8fa; }
"""


def _edits_from_debug(debug: dict[str, Any], sentences) -> dict[int, list[Edit]]:
    raw = debug.get("edits", {}) or {}
    result: dict[int, list[Edit]] = {}
    for sent in sentences:
        edits: list[Edit] = []
        for item in raw.get(str(sent.idx), []) or []:
            repl = item.get("repl", []) or []
            if isinstance(repl, str):
                repl = repl.split()
            edits.append(
                Edit(
                    start=int(item["start"]),
                    end=int(item["end"]),
                    repl=[str(x) for x in repl],
                    type=str(item.get("type", "")),
                    source=str(item.get("source", "")),
                    conf=float(item.get("conf", 0.0)),
                    frame=str(item.get("frame", FRAME_O)),
                )
            )
        result[sent.idx] = sorted(edits, key=lambda e: (e.start, e.end))
    return result


def _render_diff(before: list[str], after: list[str]) -> tuple[str, str]:
    matcher = difflib.SequenceMatcher(None, before, after, autojunk=False)
    before_parts: list[str] = []
    after_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        old = [html.escape(tok) for tok in before[i1:i2]]
        new = [html.escape(tok) for tok in after[j1:j2]]
        if tag == "equal":
            before_parts.extend(old)
            after_parts.extend(new)
        elif tag == "delete":
            before_parts.extend(f"<del>{tok}</del>" for tok in old)
        elif tag == "insert":
            after_parts.extend(f"<ins>{tok}</ins>" for tok in new)
        else:
            before_parts.extend(f"<del>{tok}</del>" for tok in old)
            after_parts.extend(f"<ins>{tok}</ins>" for tok in new)
    return " ".join(before_parts), " ".join(after_parts)


def _counts_table(title: str, counter: Counter[str]) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(key)}</td><td>{value}</td></tr>"
        for key, value in sorted(counter.items())
    )
    if not rows:
        rows = '<tr><td colspan="2">(none)</td></tr>'
    return (
        f"<h3>{html.escape(title)}</h3>"
        "<table><tr><th>key</th><th>count</th></tr>"
        f"{rows}</table>"
    )


def _candidate_rows(debug: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in debug.get("candidates", []) or []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", ""))
        if status in {"accepted"}:
            continue
        if not (status.startswith("arbitrated") or status in {"rejected", "skipped-budget"}):
            continue
        rows.append(item)
    return rows


def _candidates_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "<p>(none)</p>"
    head = (
        "<table><tr><th>sent</th><th>range</th><th>repl</th><th>source</th>"
        "<th>slug</th><th>conf</th><th>status</th><th>reason</th></tr>"
    )
    body = []
    for row in rows:
        repl = row.get("repl", [])
        if isinstance(repl, list):
            repl_str = " ".join(str(x) for x in repl)
        else:
            repl_str = str(repl)
        body.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('sent_idx', '')))}</td>"
            f"<td>{html.escape(str(row.get('start', '')))}..{html.escape(str(row.get('end', '')))}</td>"
            f"<td>{html.escape(repl_str)}</td>"
            f"<td>{html.escape(str(row.get('source', '')))}</td>"
            f"<td>{html.escape(str(row.get('slug', row.get('type', ''))))}</td>"
            f"<td>{html.escape(str(row.get('conf', '')))}</td>"
            f"<td>{html.escape(str(row.get('status', '')))}</td>"
            f"<td>{html.escape(str(row.get('reason', '')))}</td>"
            "</tr>"
        )
    return head + "".join(body) + "</table>"


def build_report_html(debug: dict[str, Any], input_path: str | Path) -> tuple[str, float]:
    """Build the report HTML and return (html_text, cost_usd)."""

    sentences = preprocess(read_text(input_path))
    edits_by_sentence = _edits_from_debug(debug, sentences)
    slug_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    blocks: list[str] = []
    for sent in sentences:
        edits = edits_by_sentence.get(sent.idx, [])
        for edit in edits:
            slug_counts[edit.type] += 1
            source_counts[edit.source] += 1
        after_tokens = apply_edits(sent.o_tokens, edits)
        before_html, after_html = _render_diff(sent.o_tokens, after_tokens)
        edit_text = "; ".join(
            f"{e.start}:{e.end}→{' '.join(e.repl) or '∅'} [{e.type}/{e.source}]"
            for e in edits
        ) or "no edits"
        blocks.append(
            "<div class=\"sentence\">"
            f"<b>Sentence {sent.idx}</b>"
            f"<div class=\"before\"><b>Before:</b> {before_html}</div>"
            f"<div class=\"after\"><b>After:</b> {after_html}</div>"
            f"<div class=\"edits\">Edits: {html.escape(edit_text)}</div>"
            "</div>"
        )
    cost = float(debug.get("llm_cost_usd", 0.0) or 0.0)
    parts = [
        "<!doctype html><html><head><meta charset=\"utf-8\">",
        "<title>grammophone report</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>grammophone report</h1>",
        f"<p class=\"cost\">LLM cost: ${cost:.6f}</p>",
        "<h2>Sentence diffs</h2>",
        "".join(blocks) or "<p>(no sentences)</p>",
        "<h2>Counts per slug</h2>",
        _counts_table("Final edits by slug", slug_counts),
        _counts_table("Final edits by source", source_counts),
        "<h2>Rejected / arbitrated candidates</h2>",
        _candidates_table(_candidate_rows(debug)),
        "</body></html>",
    ]
    return "\n".join(parts), cost


def run_report_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="grammophone report")
    parser.add_argument("--debug-json", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        debug = json.loads(Path(args.debug_json).read_text(encoding="utf-8"))
        html_text, cost = build_report_html(debug, args.input)
        Path(args.out).write_text(html_text, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Report written: {args.out}")
    print(f"LLM cost: ${cost:.6f}")
    return 0
