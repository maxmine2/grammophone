"""Compact F1 and failure-pattern dashboards for evaluations."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from grammophone.evaluate import (
    _load_debug_sources,
    compute_metrics,
    evaluate_m2_sentences,
)
from grammophone.m2 import M2Sentence, apply_edits, detokenize, read_m2
from grammophone.m2norm import canonicalize_m2


def _is_noop(edit: Any) -> bool:
    return edit.type == "noop" or (edit.start == -1 and edit.end == -1)


def _pattern(tokens: list[str], edit: Any) -> str:
    old = " ".join(tokens[edit.start : edit.end]) or "∅"
    new = " ".join(edit.repl) or "∅"
    return f"{old} → {new}"


def _edit_key(edit: Any) -> tuple[int, int, tuple[str, ...]]:
    return (edit.start, edit.end, tuple(edit.repl))


def quick_fixes(
    fn_by_slug: dict[str, int],
    fp_by_slug: dict[str, int],
    overall: dict[str, float | int],
) -> list[str]:
    fixes: list[str] = []
    if fn_by_slug:
        top = ", ".join(
            f"{slug}={count}"
            for slug, count in sorted(
                fn_by_slug.items(), key=lambda item: (-item[1], item[0])
            )[:5]
        )
        fixes.append(
            f"Missed gold edits by slug: {top}. "
            "Enable or strengthen those rules/modules."
        )
    if fp_by_slug:
        top = ", ".join(
            f"{slug}={count}"
            for slug, count in sorted(
                fp_by_slug.items(), key=lambda item: (-item[1], item[0])
            )[:5]
        )
        fixes.append(
            f"Spurious edits by slug: {top}. "
            "Inspect or --disable these slugs, or raise thresholds."
        )
    if not fixes:
        if overall.get("fn") or overall.get("fp"):
            fixes.append(
                "No clear slug pattern; inspect the sample failed sentences below."
            )
        else:
            fixes.append(
                "No residual edit failures: every gold edit matched with no spurious edits."
            )
    return fixes


def analyze_m2(
    pred: list[M2Sentence],
    gold: list[M2Sentence],
    debug_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute metrics plus failed sentences and most common edit failures."""

    raw_sources = _load_debug_sources(debug_path)
    pred, sources = canonicalize_m2(pred, raw_sources)
    gold, _ = canonicalize_m2(gold)
    report = evaluate_m2_sentences(pred, gold)
    pred_by_idx = {sent.idx: sent for sent in pred}
    gold_by_idx = {sent.idx: sent for sent in gold}
    fn_counts: Counter[tuple[str, str]] = Counter()
    fp_counts: Counter[tuple[str, str, str]] = Counter()
    fn_by_slug: Counter[str] = Counter()
    fp_by_slug: Counter[str] = Counter()
    fp_by_source: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    exact = 0
    for idx in sorted(set(pred_by_idx) | set(gold_by_idx)):
        p_sent = pred_by_idx.get(idx)
        g_sent = gold_by_idx.get(idx)
        p_tokens = list(p_sent.tokens) if p_sent else []
        g_tokens = list(g_sent.tokens) if g_sent else []
        p_edits = [e for e in (p_sent.edits if p_sent else []) if not _is_noop(e)]
        g_edits = [e for e in (g_sent.edits if g_sent else []) if not _is_noop(e)]
        p_text = detokenize(apply_edits(p_tokens, p_edits))
        g_text = detokenize(apply_edits(g_tokens, g_edits))
        p_counter = Counter(_edit_key(e) for e in p_edits)
        g_counter = Counter(_edit_key(e) for e in g_edits)
        extra = p_counter - g_counter
        missing = g_counter - p_counter
        if p_text == g_text and not extra and not missing:
            exact += 1
            continue
        missed_patterns: list[str] = []
        extra_patterns: list[str] = []
        for key, count in missing.items():
            match = next(e for e in g_edits if _edit_key(e) == key)
            pattern = _pattern(g_tokens, match)
            missed_patterns.extend([pattern] * count)
            fn_counts[(pattern, match.type)] += count
            fn_by_slug[match.type] += count
        for key, count in extra.items():
            match = next(e for e in p_edits if _edit_key(e) == key)
            pattern = _pattern(p_tokens, match)
            source = sources.get(
                (idx, match.start, match.end, tuple(match.repl)),
                match.source or "unknown",
            )
            extra_patterns.extend([pattern] * count)
            fp_counts[(pattern, match.type, source)] += count
            fp_by_slug[match.type] += count
            fp_by_source[source] += count
        failures.append(
            {
                "sent_idx": idx,
                "before": detokenize(g_tokens),
                "expected": g_text,
                "actual": p_text,
                "missed": missed_patterns,
                "extra": extra_patterns,
            }
        )
    fn_entries = [
        {"pattern": pattern, "slug": slug, "count": count}
        for (pattern, slug), count in sorted(
            fn_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    fp_entries = [
        {"pattern": pattern, "slug": slug, "source": source, "count": count}
        for (pattern, slug, source), count in sorted(
            fp_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    total = len(set(pred_by_idx) | set(gold_by_idx))
    return {
        "overall": report["overall"],
        "per_type": report["per_type"],
        "per_source": report["per_source"],
        "sentences": total,
        "exact_sentences": exact,
        "failed_sentences": total - exact,
        "fn_entries": fn_entries,
        "fp_entries": fp_entries,
        "top_false_negatives": fn_entries[:15],
        "top_false_positives": fp_entries[:15],
        "fn_by_slug": dict(fn_by_slug),
        "fp_by_slug": dict(fp_by_slug),
        "fp_by_source": dict(fp_by_source),
        "failures": failures,
        "quick_fixes": quick_fixes(
            dict(fn_by_slug), dict(fp_by_slug), report["overall"]
        ),
    }


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    def clean(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(clean(cell) for cell in row) + " |")
    return "\n".join(lines)


def _metric_cells(metrics: dict[str, Any]) -> list[str]:
    return [
        f"{metrics.get('precision', 0.0):.4f}",
        f"{metrics.get('recall', 0.0):.4f}",
        f"{metrics.get('f1', 0.0):.4f}",
        f"{metrics.get('f05', 0.0):.4f}",
        str(metrics.get("tp", 0)),
        str(metrics.get("fp", 0)),
        str(metrics.get("fn", 0)),
    ]


def _failed_rows(failures: list[dict[str, Any]], limit: int = 5) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for item in failures[:limit]:
        rows.append(
            [
                item.get("sent_idx", ""),
                str(item.get("expected", ""))[:160],
                str(item.get("actual", ""))[:160],
                "; ".join(item.get("missed", []))[:160] or "—",
                "; ".join(item.get("extra", []))[:160] or "—",
            ]
        )
    return rows


def summary_markdown(summary: dict[str, Any], title: str = "Evaluation") -> str:
    """Render an analyze_m2 result as markdown tables for notebooks."""

    overall = summary["overall"]
    lines = [
        f"### {title}",
        "",
        _table(
            [
                "Sentences",
                "Exact",
                "Failed",
                "P",
                "R",
                "F1",
                "F0.5",
                "TP",
                "FP",
                "FN",
            ],
            [
                [
                    summary.get("sentences", 0),
                    summary.get("exact_sentences", 0),
                    summary.get("failed_sentences", 0),
                    *_metric_cells(overall),
                ]
            ],
        ),
        "",
        "#### Per slug",
        _table(
            ["Slug", "P", "R", "F1", "F0.5", "TP", "FP", "FN"],
            [
                [slug, *_metric_cells(metrics)]
                for slug, metrics in sorted(
                    summary.get("per_type", {}).items(),
                    key=lambda item: (
                        -item[1].get("fn", 0),
                        -item[1].get("fp", 0),
                        item[0],
                    ),
                )
            ]
            or [["(none)", "-", "-", "-", "-", "-", "-", "-"]],
        ),
        "",
        "#### Most common missed corrections (false negatives)",
        _table(
            ["Count", "Missed pattern", "Slug"],
            [
                [entry["count"], entry["pattern"], entry["slug"]]
                for entry in summary.get("top_false_negatives", [])
            ]
            or [["0", "(none)", "-"]],
        ),
        "",
        "#### Most common spurious edits (false positives)",
        _table(
            ["Count", "Spurious pattern", "Slug", "Source"],
            [
                [entry["count"], entry["pattern"], entry["slug"], entry["source"]]
                for entry in summary.get("top_false_positives", [])
            ]
            or [["0", "(none)", "-", "-"]],
        ),
        "",
        "#### Failed sentences (first 5)",
        _table(
            ["Sent", "Expected", "Actual", "Missed", "Extra"],
            _failed_rows(summary.get("failures", []))
            or [["-", "(none)", "(none)", "-", "-"]],
        ),
        "",
        "#### Quick fixes",
        *[f"- {line}" for line in summary.get("quick_fixes", [])],
    ]
    return "\n".join(lines)


def evaluate_markdown(
    pred_path: str | Path,
    gold_path: str | Path,
    debug_path: str | Path | None = None,
    title: str = "Evaluation",
) -> str:
    """Read pred/gold M2 files and return a markdown dashboard."""

    pred = read_m2(pred_path)
    gold = read_m2(gold_path)
    summary = analyze_m2(pred, gold, debug_path)
    return summary_markdown(summary, title=title)


def run_stats_markdown(debug_path: str | Path) -> str:
    """Render pipeline run stats from debug JSON when no gold file exists."""

    path = Path(debug_path)
    if not path.is_file():
        return "### Run summary\n\nNo debug JSON found; cannot summarize the run."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"### Run summary\n\nCould not read debug JSON: {exc}"
    edits_by_sent = data.get("edits", {}) or {}
    slug_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    total_edits = 0
    for items in edits_by_sent.values():
        for item in items or []:
            total_edits += 1
            slug_counts[str(item.get("type", item.get("slug", "?")))] += 1
            source_counts[str(item.get("source", "?"))] += 1
    statuses: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for item in data.get("candidates", []) or []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "?"))
        statuses[status] += 1
        if status not in {"accepted", "arbitrated-yes"}:
            reasons[str(item.get("reason", "?"))] += 1
    cost = float(data.get("llm_cost_usd", 0.0) or 0.0)
    lines = [
        "### Run summary (no gold.m2 found, so F1 is not available)",
        "",
        f"- Sentences: {len(edits_by_sent)}",
        f"- Final edits: {total_edits}",
        f"- LLM cost: ${cost:.6f}",
        "- Candidate statuses: "
        + (", ".join(f"{k}={v}" for k, v in statuses.most_common()) or "(none)"),
        "",
        "#### Final edits by slug",
        _table(
            ["Slug", "Count"],
            [[slug, count] for slug, count in slug_counts.most_common()]
            or [["(none)", 0]],
        ),
        "",
        "#### Final edits by source",
        _table(
            ["Source", "Count"],
            [[source, count] for source, count in source_counts.most_common()]
            or [["(none)", 0]],
        ),
        "",
        "#### Top rejected / non-accepted candidate reasons",
        _table(
            ["Reason", "Count"],
            [[reason, count] for reason, count in reasons.most_common(10)]
            or [["(none)", 0]],
        ),
        "",
        "Add `/content/gold.m2` (or `/content/drive/MyDrive/gold.m2`) to get F1, "
        "failed sentences and most common failures for this run.",
    ]
    return "\n".join(lines)


def render_check_examples_markdown(payload: dict[str, Any]) -> str:
    """Render the JSON produced by scripts/check_examples.py --json-out."""

    overall = payload.get("overall", {})
    summary = payload.get("summary", {})
    lines = [
        "### All-data evaluation",
        "",
        _table(
            [
                "Pairs cleared",
                "Sentences exact",
                "Failed",
                "Residual edits",
                "P",
                "R",
                "F1",
                "F0.5",
                "TP",
                "FP",
                "FN",
            ],
            [
                [
                    f"{payload.get('pairs_cleared', 0)}/{payload.get('pairs_total', 0)}",
                    f"{payload.get('sentences_exact', 0)}/{payload.get('sentences_total', 0)}",
                    payload.get(
                        "failed_sentences",
                        summary.get(
                            "failed_sentences",
                            payload.get("sentences_total", 0)
                            - payload.get("sentences_exact", 0),
                        ),
                    ),
                    payload.get("residual_edits", 0),
                    *_metric_cells(overall),
                ]
            ],
        ),
        "",
        "#### Per pair",
        _table(
            ["Pair", "Exact/Sent", "Failed", "F1", "P", "R", "TP", "FP", "FN", "Note"],
            [
                [
                    pair.get("name", ""),
                    f"{pair.get('exact', 0)}/{pair.get('sentences', 0)}",
                    pair.get("failed_sentences", 0),
                    f"{pair.get('f1', 0.0):.4f}",
                    f"{pair.get('precision', 0.0):.4f}",
                    f"{pair.get('recall', 0.0):.4f}",
                    pair.get("tp", 0),
                    pair.get("fp", 0),
                    pair.get("fn", 0),
                    pair.get("error") or pair.get("note") or "",
                ]
                for pair in payload.get("pairs", [])
            ]
            or [["(none)", "-", "-", "-", "-", "-", "-", "-", "-", "-"]],
        ),
        "",
        "#### Per slug (all pairs)",
        _table(
            ["Slug", "P", "R", "F1", "TP", "FP", "FN"],
            [
                [slug, *_metric_cells(metrics)]
                for slug, metrics in sorted(
                    payload.get("per_type", {}).items(),
                    key=lambda item: (
                        -item[1].get("fn", 0),
                        -item[1].get("fp", 0),
                        item[0],
                    ),
                )
            ]
            or [["(none)", "-", "-", "-", "-", "-", "-"]],
        ),
        "",
        "#### Most common missed corrections (false negatives)",
        _table(
            ["Count", "Missed pattern", "Slug"],
            [
                [entry["count"], entry["pattern"], entry["slug"]]
                for entry in payload.get("top_false_negatives", [])
            ]
            or [["0", "(none)", "-"]],
        ),
        "",
        "#### Most common spurious edits (false positives)",
        _table(
            ["Count", "Spurious pattern", "Slug", "Source"],
            [
                [entry["count"], entry["pattern"], entry["slug"], entry["source"]]
                for entry in payload.get("top_false_positives", [])
            ]
            or [["0", "(none)", "-", "-"]],
        ),
        "",
        "#### Sample failed sentences",
        _table(
            ["Pair", "Sent", "Expected", "Actual", "Missed", "Extra"],
            [
                [
                    item.get("pair", ""),
                    item.get("sent_idx", ""),
                    str(item.get("expected", ""))[:160],
                    str(item.get("actual", ""))[:160],
                    "; ".join(item.get("missed", []))[:160] or "—",
                    "; ".join(item.get("extra", []))[:160] or "—",
                ]
                for item in payload.get("sample_failures", [])[:10]
            ]
            or [["-", "-", "(none)", "(none)", "-", "-"]],
        ),
        "",
        "#### Quick fixes",
        *[f"- {line}" for line in payload.get("quick_fixes", [])],
    ]
    return "\n".join(lines)
