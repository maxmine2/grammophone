"""Edit-level evaluation of predicted M2 against gold M2."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from grammophone.logging_utils import get_logger
from grammophone.m2 import M2Sentence, read_m2
from grammophone.m2norm import canonicalize_m2

logger = get_logger(__name__)

EditKey = tuple[int, int, int, tuple[str, ...]]
ACCEPTED_STATUSES = {"accepted", "arbitrated-yes"}


@dataclass
class Metrics:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    f05: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def compute_metrics(tp: int, fp: int, fn: int) -> Metrics:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    beta2 = 0.5 ** 2
    f05 = _safe_div((1 + beta2) * precision * recall, beta2 * precision + recall)
    return Metrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        f05=f05,
    )


def _extract_edits(sentences: list[M2Sentence]) -> list[tuple[EditKey, str]]:
    edits: list[tuple[EditKey, str]] = []
    for sent in sentences:
        for edit in sent.edits:
            if edit.type == "noop":
                continue
            if edit.start == -1 and edit.end == -1:
                continue
            key: EditKey = (sent.idx, edit.start, edit.end, tuple(edit.repl))
            edits.append((key, edit.type))
    return edits


def _counter(edits: list[tuple[EditKey, str]]) -> Counter[EditKey]:
    return Counter(key for key, _ in edits)


def _metrics_from_counters(
    pred: Counter[EditKey], gold: Counter[EditKey]
) -> Metrics:
    tp = sum((pred & gold).values())
    fp = sum(pred.values()) - tp
    fn = sum(gold.values()) - tp
    return compute_metrics(tp, fp, fn)


def _load_debug_sources(debug_path: str | Path | None) -> dict[EditKey, str]:
    if not debug_path:
        return {}
    try:
        data = json.loads(Path(debug_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("debug-json ignored: %s", exc)
        return {}
    candidates = data.get("candidates", []) if isinstance(data, dict) else data
    if not isinstance(candidates, list):
        return {}
    mapping: dict[EditKey, str] = {}
    for item in candidates:
        if not isinstance(item, dict):
            continue
        if item.get("status") not in ACCEPTED_STATUSES:
            continue
        try:
            sent_idx = int(item.get("sent_idx", item.get("idx", 0)))
            start = int(item["start"])
            end = int(item["end"])
            repl = item.get("repl") or []
            if isinstance(repl, str):
                repl = repl.split()
            key: EditKey = (sent_idx, start, end, tuple(str(x) for x in repl))
        except (KeyError, TypeError, ValueError):
            continue
        mapping[key] = str(item.get("source", "unknown"))
    return mapping


def evaluate_m2_sentences(
    pred: list[M2Sentence],
    gold: list[M2Sentence],
    debug_path: str | Path | None = None,
) -> dict[str, object]:
    """Evaluate parsed M2 sentences.

    Edit identity is ``(sent_idx, start, end, tuple(repl))``; type is ignored for
    matching and noop edits are ignored. Per-type rows compare only edits carrying
    that type. Per-source rows attribute predicted edits using the optional debug
    JSON and report matched predictions against the global gold set.
    """

    raw_sources = _load_debug_sources(debug_path)
    pred, sources = canonicalize_m2(pred, raw_sources)
    gold, _ = canonicalize_m2(gold)
    pred_edits = _extract_edits(pred)
    gold_edits = _extract_edits(gold)
    pred_counter = _counter(pred_edits)
    gold_counter = _counter(gold_edits)
    overall = _metrics_from_counters(pred_counter, gold_counter)

    pred_by_type: dict[str, Counter[EditKey]] = defaultdict(Counter)
    gold_by_type: dict[str, Counter[EditKey]] = defaultdict(Counter)
    for key, slug in pred_edits:
        pred_by_type[slug][key] += 1
    for key, slug in gold_edits:
        gold_by_type[slug][key] += 1
    types = sorted(set(pred_by_type) | set(gold_by_type))
    per_type: dict[str, dict[str, float | int]] = {}
    for slug in types:
        pred_t = pred_by_type.get(slug, Counter())
        gold_t = gold_by_type.get(slug, Counter())
        pred_matched = pred_t & gold_counter
        gold_matched = gold_t & pred_counter
        tp_t = sum((pred_matched | gold_matched).values())
        fp_t = sum(pred_t.values()) - sum(pred_matched.values())
        fn_t = sum(gold_t.values()) - sum(gold_matched.values())
        per_type[slug] = compute_metrics(tp_t, fp_t, fn_t).as_dict()

    pred_by_source: dict[str, Counter[EditKey]] = defaultdict(Counter)
    for key, _slug in pred_edits:
        pred_by_source[sources.get(key, "unknown")][key] += 1
    per_source: dict[str, dict[str, float | int]] = {}
    for source in sorted(pred_by_source):
        pred_c = pred_by_source[source]
        matched = sum((pred_c & gold_counter).values())
        pred_total = sum(pred_c.values())
        gold_total = sum(gold_counter.values())
        precision = _safe_div(matched, pred_total)
        recall = _safe_div(matched, gold_total)
        beta2 = 0.25
        f1 = _safe_div(2 * precision * recall, precision + recall)
        f05 = _safe_div(
            (1 + beta2) * precision * recall, beta2 * precision + recall
        )
        per_source[source] = {
            "tp": matched,
            "fp": pred_total - matched,
            "fn": gold_total - matched,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "f05": f05,
        }

    return {
        "overall": overall.as_dict(),
        "per_type": per_type,
        "per_source": per_source,
    }


def evaluate_files(
    pred_path: str | Path,
    gold_path: str | Path,
    debug_path: str | Path | None = None,
) -> dict[str, object]:
    pred = read_m2(pred_path)
    gold = read_m2(gold_path)
    return evaluate_m2_sentences(pred, gold, debug_path)


def format_report(report: dict[str, object]) -> str:
    """Human-readable evaluation report."""

    def one_line(m: dict[str, float | int]) -> str:
        return (
            f"P={m['precision']:.4f} R={m['recall']:.4f} "
            f"F1={m['f1']:.4f} F0.5={m['f05']:.4f} "
            f"(TP={m['tp']} FP={m['fp']} FN={m['fn']})"
        )

    lines = ["Overall: " + one_line(report["overall"])]  # type: ignore[arg-type]
    per_type = report.get("per_type", {})
    lines.append("Per type:")
    if isinstance(per_type, dict) and per_type:
        for slug in sorted(per_type):
            lines.append(f"  {slug}: " + one_line(per_type[slug]))
    else:
        lines.append("  (none)")
    per_source = report.get("per_source", {})
    lines.append("Per source:")
    if isinstance(per_source, dict) and per_source:
        for source in sorted(per_source):
            lines.append(f"  {source}: " + one_line(per_source[source]))
    else:
        lines.append("  (none)")
    return "\n".join(lines)
