#!/usr/bin/env python3
"""LLM-only minimal-edit baseline (not integrated into grammophone package)."""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT), str(ROOT / "src")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import requests  # noqa: E402
from razdel import sentenize, tokenize  # noqa: E402

from grammophone.budget import Budget  # noqa: E402
from grammophone.evaluate import evaluate_files, format_report  # noqa: E402
from grammophone.llm.manager import build_backends  # noqa: E402
from grammophone.m2 import format_m2, read_m2  # noqa: E402
from grammophone.types import FRAME_O, Edit, Sentence  # noqa: E402

MINIMAL_INSTRUCTION = (
    "исправь только орфографию, пунктуацию, грамматику; "
    "не перефразируй; верни только исправленный текст"
)
SLUG = "llm.baseline"


def _sentences(paragraph: str) -> list[tuple[str, list[str]]]:
    result: list[tuple[str, list[str]]] = []
    for sent in sentenize(paragraph):
        text = sent.text.strip()
        if not text:
            continue
        tokens = [tok.text for tok in tokenize(text) if tok.text]
        if tokens:
            result.append((text, tokens))
    return result


def _edits_from_diff(old_tokens: list[str], new_tokens: list[str]) -> list[Edit]:
    matcher = difflib.SequenceMatcher(None, old_tokens, new_tokens, autojunk=False)
    edits: list[Edit] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        edits.append(
            Edit(
                start=i1,
                end=i2,
                repl=list(new_tokens[j1:j2]),
                type=SLUG,
                source=SLUG,
                conf=1.0,
                frame=FRAME_O,
            )
        )
    return edits


def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.strip())
    return [part.strip() for part in parts if part.strip()]


def ask_chat_correction(
    backend: Any, paragraph: str, timeout: float = 60.0
) -> tuple[str, int | None, int | None]:
    """Send one paragraph with the minimal-edit instruction; return text + usage."""

    body = {
        "model": backend.model,
        "messages": [
            {"role": "system", "content": MINIMAL_INSTRUCTION},
            {"role": "user", "content": paragraph},
        ],
        "temperature": 0,
    }
    response = requests.post(
        backend._url(), headers=backend._headers(), json=body, timeout=timeout
    )
    status = getattr(response, "status_code", None)
    if status is None or status < 200 or status >= 300:
        raise RuntimeError(f"chat HTTP {status}: {(getattr(response, 'text', '') or '')[:300]}")
    payload = response.json()
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("chat response has no choices")
    message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
    content = str(message.get("content", "")).strip()
    usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
    in_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    out_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return content, in_tokens, out_tokens


def _chat_backend() -> Any | None:
    backends = build_backends("chat")
    return backends[0] if backends else None


def build_baseline_m2(
    input_text: str,
    out_path: str | Path,
    budget: Budget,
    backend: Any | None = None,
) -> tuple[Path, int, int, float]:
    """Run baseline over paragraphs and write M2; returns path + token/cost totals."""

    backend = backend or _chat_backend()
    if backend is None:
        raise RuntimeError(
            "chat backend not configured: set GRAMMOPHONE_CHAT_MODEL and key env vars"
        )
    sentences: list[Sentence] = []
    edits_by_sentence: dict[int, list[Edit]] = {}
    total_in = 0
    total_out = 0
    total_cost = 0.0
    sent_idx = 0
    for paragraph in _paragraphs(input_text):
        corrected, usage_in, usage_out = ask_chat_correction(backend, paragraph)
        in_tokens = usage_in if isinstance(usage_in, int) else budget.estimate_tokens([paragraph])
        out_tokens = usage_out if isinstance(usage_out, int) else budget.estimate_tokens([corrected])
        total_in += in_tokens
        total_out += out_tokens
        total_cost += budget.charge("chat", in_tokens, out_tokens)
        in_sents = _sentences(paragraph)
        out_sents = _sentences(corrected)
        if len(in_sents) != len(out_sents):
            print(
                f"WARNING: sentence count mismatch for paragraph "
                f"({len(in_sents)} vs {len(out_sents)}); skipping edits",
                file=sys.stderr,
            )
            out_sents = []
        for pos, (text, tokens) in enumerate(in_sents):
            new_tokens = out_sents[pos][1] if pos < len(out_sents) else tokens
            sentences.append(
                Sentence(idx=sent_idx, text=text, o_tokens=tokens, protected_o=set())
            )
            edits_by_sentence[sent_idx] = _edits_from_diff(tokens, new_tokens)
            sent_idx += 1
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_m2(sentences, edits_by_sentence), encoding="utf-8")
    return path, total_in, total_out, total_cost


def paragraph_response_text(backend: Any, paragraph: str) -> str:
    text, _in_tok, _out_tok = ask_chat_correction(backend, paragraph)
    return text


def disagreement_lines(system_m2: str | Path, baseline_m2: str | Path) -> list[str]:
    """List per-sentence edits proposed by only one system."""

    system = read_m2(system_m2)
    baseline = read_m2(baseline_m2)
    system_by = {s.idx: s for s in system}
    baseline_by = {s.idx: s for s in baseline}
    lines: list[str] = []
    for idx in sorted(set(system_by) | set(baseline_by)):
        sys_sent = system_by.get(idx)
        base_sent = baseline_by.get(idx)
        tokens = (sys_sent or base_sent).tokens if (sys_sent or base_sent) else []
        sys_keys = {
            (e.start, e.end, tuple(e.repl))
            for e in (sys_sent.edits if sys_sent else [])
        }
        base_keys = {
            (e.start, e.end, tuple(e.repl))
            for e in (base_sent.edits if base_sent else [])
        }
        only_sys = sorted(sys_keys - base_keys)
        only_base = sorted(base_keys - sys_keys)
        if not only_sys and not only_base:
            continue
        lines.append(f"S {idx}: {' '.join(tokens)}")
        for start, end, repl in only_sys:
            lines.append(
                f"  only system: [{start}:{end}] -> {' '.join(repl) or '∅'}"
            )
        for start, end, repl in only_base:
            lines.append(
                f"  only baseline: [{start}:{end}] -> {' '.join(repl) or '∅'}"
            )
    return lines


def _print_eval(label: str, pred: str | Path, gold: str | Path, debug: str | None) -> None:
    report = evaluate_files(pred, gold, debug)
    print(f"\n=== {label} ===")
    print(format_report(report))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM-only minimal-edit baseline")
    parser.add_argument("input", help="input UTF-8 text file")
    parser.add_argument("--out", default="baseline_llm.m2")
    parser.add_argument("--gold", default=None, help="gold M2 for comparison")
    parser.add_argument("--pred", default=None, help="system M2 for disagreement/eval")
    parser.add_argument("--debug-json", default=None, help="system debug JSON")
    parser.add_argument("--budget-usd", type=float, default=0.05)
    args = parser.parse_args(argv)
    try:
        input_text = Path(args.input).read_text(encoding="utf-8", errors="replace")
        path, total_in, total_out, cost = build_baseline_m2(
            input_text, args.out, Budget(args.budget_usd)
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Baseline M2 written: {path}")
    print(
        f"Tokens in/out: {total_in}/{total_out}; "
        f"estimated cost: ${cost:.6f} (budget cap ${args.budget_usd:.2f})"
    )
    if args.gold:
        _print_eval("baseline vs gold", path, args.gold, None)
        if args.pred:
            _print_eval("system vs gold", args.pred, args.gold, args.debug_json)
    if args.pred:
        lines = disagreement_lines(args.pred, path)
        print("\n=== per-sentence disagreements (edits only one system proposed) ===")
        print("\n".join(lines) if lines else "(none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
