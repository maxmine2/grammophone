"""Canonical M2 normalization for evaluation.

Predicted and gold M2 files may express the same correction differently:
replacement tokens can be grouped or split across edits, edit spans may cover
neighboring fixes, and ``ё``/``е`` variants are treated as noise by the
pipeline. Evaluation compares canonical edits derived from the normalized
final tokens so those differences do not become false positives/negatives.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Any

from grammophone.m2 import M2Sentence, apply_edits
from grammophone.types import FRAME_O, Edit

EvalKey = tuple[int, int, int, tuple[str, ...]]


def normalize_token(token: str) -> str:
    """Normalize a token for evaluation (Unicode NFC, ё/Ё -> е/Е)."""

    return (
        unicodedata.normalize("NFC", token)
        .replace("ё", "е")
        .replace("Ё", "Е")
    )


def normalize_text(text: str) -> str:
    """Normalize plain text for evaluation (NFC, ё/Ё -> е/Е)."""

    return (
        unicodedata.normalize("NFC", text)
        .replace("ё", "е")
        .replace("Ё", "Е")
    )


def _active_edits(sentence: M2Sentence) -> list[Edit]:
    edits = [
        edit
        for edit in sentence.edits
        if edit.type != "noop" and not (edit.start == -1 and edit.end == -1)
    ]
    return sorted(edits, key=lambda edit: (edit.start, edit.end))


def _align_tokens(
    original: list[str], corrected: list[str]
) -> list[tuple[int, int, int, int, bool]]:
    """Deterministic token-level Levenshtein alignment.

    Each token substitution/deletion/insertion becomes its own aligned block,
    so adjacent corrections stay separate while grouped-vs-split raw M2 edits
    with the same final tokens produce the same canonical edit set.
    """

    n, m = len(original), len(corrected)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = 0 if original[i - 1] == corrected[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + sub_cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )
    ops: list[tuple[int, int, int, int, bool]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub_cost = 0 if original[i - 1] == corrected[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + sub_cost:
                ops.append(
                    (i - 1, i, j - 1, j, original[i - 1] == corrected[j - 1])
                )
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append((i - 1, i, j, j, False))
            i -= 1
        else:
            ops.append((i, i, j - 1, j, False))
            j -= 1
    ops.reverse()
    return ops


def canonicalize_sentence(
    sentence: M2Sentence,
    sources: dict[EvalKey, str] | None = None,
) -> tuple[M2Sentence, dict[EvalKey, str]]:
    """Return a copy with normalized tokens and canonical per-token edits."""

    raw_edits = _active_edits(sentence)
    original_tokens = [normalize_token(token) for token in sentence.tokens]
    corrected_raw = apply_edits(sentence.tokens, raw_edits)
    corrected_tokens = [normalize_token(token) for token in corrected_raw]

    spans: list[tuple[int, int, int, int, str, str]] = []
    offset = 0
    for edit in raw_edits:
        corrected_start = edit.start + offset
        corrected_end = corrected_start + len(edit.repl)
        offset += len(edit.repl) - (edit.end - edit.start)
        raw_key: EvalKey = (
            sentence.idx,
            edit.start,
            edit.end,
            tuple(edit.repl),
        )
        source = (
            sources.get(raw_key, edit.source or "m2")
            if sources is not None
            else (edit.source or "m2")
        )
        spans.append(
            (
                edit.start,
                edit.end,
                corrected_start,
                corrected_end,
                edit.type,
                source,
            )
        )

    canonical_edits: list[Edit] = []
    source_map: dict[EvalKey, str] = {}
    for i1, i2, j1, j2, equal in _align_tokens(
        original_tokens, corrected_tokens
    ):
        if equal:
            continue
        repl = list(corrected_tokens[j1:j2])
        type_counts: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()
        for s1, s2, c1, c2, edit_type, source in spans:
            orig_hit = (
                s1 < i2 and s2 > i1
                if i2 > i1
                else s1 <= i1 <= s2
            )
            corr_hit = (
                c1 < j2 and c2 > j1
                if j2 > j1
                else c1 <= j1 <= c2
            )
            if orig_hit or corr_hit:
                type_counts[edit_type] += 1
                source_counts[source] += 1
        slug = type_counts.most_common(1)[0][0] if type_counts else "normalized"
        source = source_counts.most_common(1)[0][0] if source_counts else "eval"
        key: EvalKey = (sentence.idx, i1, i2, tuple(repl))
        canonical_edits.append(
            Edit(
                start=i1,
                end=i2,
                repl=repl,
                type=slug,
                source=source,
                conf=1.0,
                frame=FRAME_O,
            )
        )
        source_map[key] = source
    normalized = M2Sentence(
        idx=sentence.idx,
        tokens=original_tokens,
        edits=canonical_edits,
    )
    return normalized, source_map


def canonicalize_m2(
    sentences: list[M2Sentence],
    sources: dict[EvalKey, str] | None = None,
) -> tuple[list[M2Sentence], dict[EvalKey, str]]:
    """Canonicalize all sentences and return the canonical key -> source map."""

    result: list[M2Sentence] = []
    source_map: dict[EvalKey, str] = {}
    for sentence in sentences:
        normalized, sentence_sources = canonicalize_sentence(sentence, sources)
        result.append(normalized)
        source_map.update(sentence_sources)
    return result, source_map


def edit_key(edit: Edit, sent_idx: int) -> EvalKey:
    return (sent_idx, edit.start, edit.end, tuple(edit.repl))


def pattern_for_edit(
    tokens: list[str], edit: Edit
) -> str:
    old = " ".join(tokens[edit.start : edit.end]) or "∅"
    new = " ".join(edit.repl) or "∅"
    return f"{old} → {new}"


def debug_sources(debug_path: str | Any | None) -> dict[EvalKey, str]:
    """Load accepted candidate raw edit keys and their sources."""

    import json
    from pathlib import Path

    if not debug_path:
        return {}
    try:
        data = json.loads(Path(debug_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    candidates = data.get("candidates", []) if isinstance(data, dict) else data
    if not isinstance(candidates, list):
        return {}
    mapping: dict[EvalKey, str] = {}
    for item in candidates:
        if not isinstance(item, dict):
            continue
        if item.get("status") not in {"accepted", "arbitrated-yes"}:
            continue
        try:
            sent_idx = int(item.get("sent_idx", item.get("idx", 0)))
            start = int(item["start"])
            end = int(item["end"])
            repl = item.get("repl") or []
            if isinstance(repl, str):
                repl = repl.split()
            key: EvalKey = (
                sent_idx,
                start,
                end,
                tuple(str(x) for x in repl),
            )
        except (KeyError, TypeError, ValueError):
            continue
        mapping[key] = str(item.get("source", "unknown"))
    return mapping
