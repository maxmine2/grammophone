#!/usr/bin/env python3
"""Send sentences to RouterAI with a plain prompt and score against gold M2."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for extra in (str(SCRIPT_DIR), str(ROOT), str(ROOT / "src")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import requests  # noqa: E402
from razdel import tokenize  # noqa: E402

from example_pairs import (  # noqa: E402
    PAIRS_DIR,
    ExamplePair,
    build_benchmark_pair,
    load_pairs,
)
from grammophone.analysis import analyze_m2, summary_markdown  # noqa: E402
from grammophone.m2 import format_m2, format_text, read_m2  # noqa: E402
from grammophone.textproc import preprocess, read_text  # noqa: E402
from grammophone.types import FRAME_O, Edit, Sentence  # noqa: E402

ROUTERAI_CHAT_URL = "https://routerai.ru/api/v1/chat/completions"
DEFAULT_PAIRS = ("sample", "synthetic")
LLM_SLUG = "llm.first"
RETRYABLE_STATUSES = {408, 409, 429, 500, 502, 503, 504}
FENCE_RE = re.compile(r"^```[^\n]*\n(.*?)\n```\s*$", re.S)


def _prompt_sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def clean_response(text: str) -> str:
    cleaned = text.strip()
    match = FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    return cleaned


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
                type=LLM_SLUG,
                source=LLM_SLUG,
                conf=1.0,
                frame=FRAME_O,
            )
        )
    return edits


def ask_routerai(
    api_key: str,
    model: str,
    prompt: str,
    sentence: str,
    timeout: float = 60.0,
    max_retries: int = 3,
) -> tuple[str, dict[str, Any]]:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": sentence},
        ],
        "temperature": 0,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    last_error = "unknown error"
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                ROUTERAI_CHAT_URL, headers=headers, json=body, timeout=timeout
            )
        except requests.RequestException as exc:
            last_error = f"network error: {exc}"
        else:
            status = response.status_code
            if 200 <= status < 300:
                try:
                    payload = response.json()
                except ValueError as exc:
                    last_error = f"invalid JSON response: {exc}"
                else:
                    choices = payload.get("choices") if isinstance(payload, dict) else None
                    message = (
                        choices[0].get("message", {})
                        if isinstance(choices, list)
                        and choices
                        and isinstance(choices[0], dict)
                        else {}
                    )
                    content = message.get("content") if isinstance(message, dict) else None
                    cleaned = clean_response(str(content)) if content is not None else ""
                    if cleaned:
                        usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
                        return cleaned, usage if isinstance(usage, dict) else {}
                    last_error = "empty response"
            elif status in RETRYABLE_STATUSES:
                last_error = f"HTTP {status}: {response.text[:300]}"
            else:
                raise RuntimeError(f"HTTP {status}: {response.text[:300]}")
        if attempt < max_retries:
            time.sleep(min(2 ** (attempt - 1), 10))
    raise RuntimeError(last_error)


def _load_response_cache(
    path: Path, model: str, prompt_sha: str, sentences: list[Sentence]
) -> dict[int, str]:
    cached: dict[int, str] = {}
    if not path.is_file():
        return cached
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("model") != model or record.get("prompt_sha") != prompt_sha:
            continue
        idx = record.get("idx")
        content = record.get("content")
        if (
            isinstance(idx, int)
            and 0 <= idx < len(sentences)
            and record.get("sentence") == sentences[idx].text
            and isinstance(content, str)
            and content
        ):
            cached[idx] = content
    return cached


def _resolve_inputs(
    args: argparse.Namespace, out_dir: Path
) -> tuple[list[Sentence], Path, list[tuple[str, int, int]]]:
    if args.input or args.gold:
        if not (args.input and args.gold):
            raise ValueError("--input and --gold must be provided together")
        input_path = Path(args.input)
        gold_path = Path(args.gold)
        sentences = preprocess(read_text(input_path))
        gold_count = len(read_m2(gold_path))
        if gold_count != len(sentences):
            raise ValueError(
                f"input has {len(sentences)} sentences but gold has {gold_count}"
            )
        return sentences, gold_path, [("all", 0, len(sentences))]
    wanted = args.pair or list(DEFAULT_PAIRS)
    pairs = {pair.name: pair for pair in load_pairs(PAIRS_DIR)}
    missing = [name for name in wanted if name not in pairs]
    if missing:
        raise ValueError(
            f"unknown pair(s): {', '.join(missing)}; available: {', '.join(pairs)}"
        )
    selected: list[ExamplePair] = [pairs[name] for name in wanted]
    ranges: list[tuple[str, int, int]] = []
    cursor = 0
    for pair in selected:
        count = len(read_m2(pair.gold_path))
        ranges.append((pair.name, cursor, cursor + count))
        cursor += count
    combined = build_benchmark_pair(selected, out_dir, name="sentences")
    sentences = preprocess(read_text(combined.input_path))
    if len(sentences) != cursor:
        raise ValueError(
            f"combined input has {len(sentences)} sentences but expected {cursor}"
        )
    return sentences, combined.gold_path, ranges


def _write_m2_outputs(
    sentences: list[Sentence],
    results: dict[int, str],
    pred_m2: Path,
) -> None:
    m2_sentences: list[Sentence] = []
    edits_by_sentence: dict[int, list[Edit]] = {}
    for idx, sent in enumerate(sentences):
        old_tokens = list(sent.o_tokens)
        corrected = results.get(idx)
        if corrected is None:
            new_tokens = old_tokens
        else:
            new_tokens = [tok.text for tok in tokenize(corrected) if tok.text]
        m2_sentences.append(
            Sentence(
                idx=idx,
                text=sent.text,
                o_tokens=old_tokens,
                protected_o=set(sent.protected_o),
            )
        )
        edits_by_sentence[idx] = _edits_from_diff(old_tokens, new_tokens)
    pred_m2.write_text(
        format_m2(m2_sentences, edits_by_sentence), encoding="utf-8"
    )
    pred_m2.with_suffix(".txt").write_text(
        format_text(m2_sentences, edits_by_sentence), encoding="utf-8"
    )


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


def _pair_markdown(
    ranges: list[tuple[str, int, int]],
    pred_path: Path,
    gold_path: Path,
) -> tuple[str, list[dict[str, Any]]]:
    if len(ranges) <= 1 and ranges and ranges[0][0] == "all":
        return "", []
    pred = read_m2(pred_path)
    gold = read_m2(gold_path)
    rows: list[str] = []
    entries: list[dict[str, Any]] = []
    for name, start, end in ranges:
        summary = analyze_m2(pred[start:end], gold[start:end])
        overall = summary["overall"]
        entries.append(
            {
                "name": name,
                "sentences": summary["sentences"],
                "exact_sentences": summary["exact_sentences"],
                "failed_sentences": summary["failed_sentences"],
                "overall": overall,
                "per_type": summary["per_type"],
                "top_false_negatives": summary["top_false_negatives"],
                "top_false_positives": summary["top_false_positives"],
            }
        )
        rows.append(
            "| "
            + " | ".join(
                [
                    name,
                    f"{summary['exact_sentences']}/{summary['sentences']}",
                    str(summary["failed_sentences"]),
                    *_metric_cells(overall),
                ]
            )
            + " |"
        )
    lines = [
        "",
        "#### Per pair",
        "| Pair | Exact/Sent | Failed | P | R | F1 | F0.5 | TP | FP | FN |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        *rows,
    ]
    return "\n".join(lines), entries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="RouterAI model slug, e.g. google/gemini-decision-2"
    )
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", help="system prompt sent with every sentence")
    prompt_group.add_argument("--prompt-file", help="UTF-8 file with the system prompt")
    parser.add_argument(
        "--api-key",
        default=None,
        help="RouterAI API key (default: ROUTERAI_API_KEY env var)",
    )
    parser.add_argument("--input", default=None, help="input UTF-8 text file")
    parser.add_argument("--gold", default=None, help="gold M2 file")
    parser.add_argument(
        "--pair",
        action="append",
        default=None,
        help="example pair name from manifest (default: sample and synthetic = 504 sentences)",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "internal" / "llm_first"),
        help="directory for sentences cache, pred files and reports",
    )
    parser.add_argument("--workers", type=int, default=8, help="parallel requests")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout seconds")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse successful cached responses for the same model and prompt",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    api_key = args.api_key or os.environ.get("ROUTERAI_API_KEY", "").strip()
    if not api_key:
        print(
            "error: RouterAI key missing; set ROUTERAI_API_KEY or pass --api-key",
            file=sys.stderr,
        )
        return 2
    if args.workers < 1:
        print("error: --workers must be >= 1", file=sys.stderr)
        return 2
    prompt = (
        Path(args.prompt_file).read_text(encoding="utf-8")
        if args.prompt_file
        else str(args.prompt)
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        sentences, gold_path, ranges = _resolve_inputs(args, out_dir)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    prompt_sha = _prompt_sha(prompt)
    responses_path = out_dir / "responses.jsonl"
    cached = (
        _load_response_cache(responses_path, args.model, prompt_sha, sentences)
        if args.resume
        else {}
    )
    pending = [idx for idx in range(len(sentences)) if idx not in cached]
    mode = "a" if args.resume and responses_path.exists() else "w"
    started = time.time()
    errors: list[str] = []
    total_in = 0
    total_out = 0
    completed = len(cached)
    print(
        f"model={args.model} sentences={len(sentences)} pending={len(pending)} "
        f"workers={args.workers} out_dir={out_dir.resolve()}",
        flush=True,
    )

    def work(idx: int) -> dict[str, Any]:
        sentence_text = sentences[idx].text
        try:
            content, usage = ask_routerai(
                api_key,
                args.model,
                prompt,
                sentence_text,
                timeout=args.timeout,
                max_retries=args.max_retries,
            )
            return {
                "idx": idx,
                "model": args.model,
                "prompt_sha": prompt_sha,
                "sentence": sentence_text,
                "content": content,
                "usage": usage,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "idx": idx,
                "model": args.model,
                "prompt_sha": prompt_sha,
                "sentence": sentence_text,
                "content": None,
                "usage": {},
                "error": str(exc),
            }

    with responses_path.open(mode, encoding="utf-8") as log:
        def record_result(record: dict[str, Any]) -> None:
            nonlocal completed, total_in, total_out
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            idx = record["idx"]
            if record.get("content"):
                cached[idx] = str(record["content"])
                usage = record.get("usage") or {}
                in_tok = usage.get("prompt_tokens", usage.get("input_tokens"))
                out_tok = usage.get("completion_tokens", usage.get("output_tokens"))
                if isinstance(in_tok, int):
                    total_in += in_tok
                if isinstance(out_tok, int):
                    total_out += out_tok
            else:
                errors.append(f"#{idx}: {record.get('error')}")
            completed += 1
            if completed % 25 == 0 or completed == len(sentences):
                elapsed = time.time() - started
                print(
                    f"progress: {completed}/{len(sentences)} "
                    f"errors={len(errors)} elapsed={elapsed:.1f}s",
                    flush=True,
                )

        if args.workers == 1:
            for idx in pending:
                record_result(work(idx))
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(work, idx) for idx in pending]
                for future in as_completed(futures):
                    record_result(future.result())

    pred_m2 = out_dir / f"pred_{timestamp}.m2"
    _write_m2_outputs(sentences, cached, pred_m2)
    pred = read_m2(pred_m2)
    gold = read_m2(gold_path)
    summary = analyze_m2(pred, gold)
    title = f"LLM-first evaluation: {args.model}"
    markdown = summary_markdown(summary, title=title)
    pair_section, pair_entries = _pair_markdown(ranges, pred_m2, gold_path)
    if pair_section:
        markdown = markdown + "\n" + pair_section
    summary_md = out_dir / f"summary_{timestamp}.md"
    summary_json = out_dir / f"summary_{timestamp}.json"
    summary_md.write_text(markdown + "\n", encoding="utf-8")
    payload = {
        "timestamp": timestamp,
        "model": args.model,
        "prompt": prompt,
        "prompt_sha": prompt_sha,
        "sentences": len(sentences),
        "responses": len(cached),
        "errors": errors,
        "elapsed_seconds": round(time.time() - started, 2),
        "usage": {"prompt_tokens": total_in, "completion_tokens": total_out},
        "gold_path": str(gold_path),
        "pred_m2": str(pred_m2),
        "summary": summary,
        "pairs": pair_entries,
    }
    summary_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(markdown)
    print(
        f"\nwrote: {pred_m2.resolve()} "
        f"{pred_m2.with_suffix('.txt').resolve()} "
        f"{summary_md.resolve()} "
        f"{summary_json.resolve()}"
    )
    if errors:
        print(f"\nerrors ({len(errors)}):")
        for line in errors[:20]:
            print(f"  {line}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
