
#!/usr/bin/env python3
"""Run grammophone over the paired examples and report whether it clears them."""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for extra in (str(SCRIPT_DIR), str(ROOT), str(ROOT / "src")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from razdel import tokenize  # noqa: E402

from example_pairs import (  # noqa: E402
    PAIRS_DIR,
    ExamplePair,
    build_pairs,
    load_benchmark,
    load_pairs,
)
from grammophone.config import (  # noqa: E402
    Config,
    DEFAULT_MODULES,
    DEFAULT_PUNCT_LABELS,
    parse_csv,
    parse_punct_labels,
)
from grammophone.m2 import apply_edits, detokenize, read_m2  # noqa: E402
from grammophone.pipeline import run_pipeline  # noqa: E402
from grammophone.textproc import preprocess, read_text  # noqa: E402


@dataclass
class Failure:
    idx: int
    before: str
    expected: str
    actual: str
    left: list[str]


@dataclass
class PairCheck:
    name: str
    sentences: int
    exact: int
    baseline_errors: int
    residual_errors: int
    seconds: float
    note: str = ""
    failures: list[Failure] = field(default_factory=list)
    error: str = ""

    @property
    def all_clear(self) -> bool:
        return not self.error and self.sentences > 0 and self.exact == self.sentences


def _tokens(text: str) -> list[str]:
    return [tok.text for tok in tokenize(text) if tok.text]


def _same_text(a: str, b: str) -> bool:
    return " ".join(a.split()) == " ".join(b.split())


def _diff_ops(a: list[str], b: list[str]) -> list[str]:
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        old = " ".join(a[i1:i2]) or "∅"
        new = " ".join(b[j1:j2]) or "∅"
        parts.append(f"{old} -> {new}")
    return parts


def _expected_texts(gold_path: Path) -> list[str]:
    return [
        detokenize(apply_edits(sent.tokens, sent.edits))
        for sent in read_m2(gold_path)
    ]


def _limited_input(pair: ExamplePair, limit: int, tmpdir: Path) -> Path:
    if limit <= 0:
        return pair.input_path
    sents = preprocess(read_text(pair.input_path))
    if len(sents) <= limit:
        return pair.input_path
    lines = [detokenize(sent.o_tokens) for sent in sents[:limit]]
    path = tmpdir / f"{pair.name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        device=args.device,
        llm_backend=args.llm_backend,
        budget_usd=args.budget_usd,
        modules=parse_csv(args.modules) or DEFAULT_MODULES,
        disabled=parse_csv(args.disable),
        punct_labels=parse_punct_labels(args.punct_labels),
        t_ins=args.t_ins,
        t_del=args.t_del,
        t_rep=args.t_rep,
        weights_dir=args.weights_dir,
        weights_url=args.weights_url,
        debug_json=None,
        verbose=args.verbose,
        output_format="both",
        noop_style="line",
    )


def check_pair(
    pair: ExamplePair,
    config: Config,
    output_dir: Path,
    limit: int = 0,
    tmpdir: Path | None = None,
    show_failing: int = 0,
) -> PairCheck:
    """Run the pipeline on one pair and compare output text with gold text."""

    started = time.time()
    expected = _expected_texts(pair.gold_path)
    if limit > 0:
        expected = expected[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{pair.name}.m2"
    if config.debug_json:
        debug_path = str(output_dir / f"{pair.name}.debug.json")
        config = Config(**{**config.__dict__, "debug_json": debug_path})
    try:
        if tmpdir is not None:
            input_path = _limited_input(pair, limit, tmpdir)
        else:
            input_path = pair.input_path
        result = run_pipeline(input_path, out_path, config)
    except Exception as exc:  # noqa: BLE001 - report, continue other pairs
        return PairCheck(
            pair.name, 0, 0, 0, 0, time.time() - started, pair.note,
            error=str(exc),
        )
    exact = baseline_errors = residual_errors = 0
    failures: list[Failure] = []
    total = len(result.sentences)
    for i, sent in enumerate(result.sentences):
        actual_tokens = apply_edits(
            sent.o_tokens, result.edits_by_sentence.get(sent.idx, [])
        )
        actual_text = detokenize(actual_tokens)
        exp_text = expected[i] if i < len(expected) else ""
        expected_tokens = _tokens(exp_text)
        base_ops = _diff_ops(sent.o_tokens, expected_tokens)
        left_ops = _diff_ops(actual_tokens, expected_tokens)
        baseline_errors += len(base_ops)
        residual_errors += len(left_ops)
        if _same_text(actual_text, exp_text):
            exact += 1
        elif len(failures) < show_failing:
            failures.append(
                Failure(i, sent.text, exp_text, actual_text, left_ops)
            )
    if len(expected) != total:
        failures.append(
            Failure(
                -1, "", f"{len(expected)} gold sentences",
                f"{total} output sentences", [],
            )
        )
    return PairCheck(
        pair.name, total, exact, baseline_errors, residual_errors,
        time.time() - started, pair.note, failures,
    )


@contextmanager
def _keep_spelling_model() -> Iterator[None]:
    try:
        from grammophone.modules import spelling as spelling_mod
    except Exception:  # noqa: BLE001
        yield
        return
    original = getattr(spelling_mod, "release_model", None)
    if original is None:
        yield
        return
    spelling_mod.release_model = lambda: None  # type: ignore[assignment]
    try:
        yield
    finally:
        spelling_mod.release_model = original  # type: ignore[assignment]
        try:
            original()
        except Exception:  # noqa: BLE001
            pass


def _print_row(check: PairCheck) -> None:
    status = "CLEAR" if check.all_clear else ("ERROR" if check.error else "FAIL")
    note = f"  [{check.note}]" if check.note else ""
    if check.error:
        print(f"{check.name:<24} ERROR: {check.error}")
        return
    print(
        f"{check.name:<24} {check.exact:>4}/{check.sentences:<4} exact  "
        f"errors {check.baseline_errors:>4} -> {check.residual_errors:<4}  "
        f"{status}  {check.seconds:.1f}s{note}"
    )


def _print_failures(check: PairCheck) -> None:
    for fail in check.failures:
        label = "sentence" if fail.idx >= 0 else "count"
        print(f"  {check.name} #{fail.idx} ({label})")
        if fail.idx >= 0:
            print(f"    before  : {fail.before}")
            print(f"    expected: {fail.expected}")
            print(f"    actual  : {fail.actual}")
            print(f"    left    : {'; '.join(fail.left) or '(none)'}")
        else:
            print(f"    expected: {fail.expected}")
            print(f"    actual  : {fail.actual}")


def _pair_key(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def select_pairs(
    pairs: list[ExamplePair], wanted: list[str]
) -> tuple[list[ExamplePair], list[str]]:
    selected: list[ExamplePair] = []
    missing: list[str] = []
    for name in wanted:
        exact = [pair for pair in pairs if pair.name == name]
        if exact:
            selected.extend(exact)
            continue
        key = _pair_key(name)
        fuzzy = [pair for pair in pairs if _pair_key(pair.name) == key]
        if len(fuzzy) == 1:
            selected.append(fuzzy[0])
        else:
            missing.append(name)
    seen: set[str] = set()
    unique = []
    for pair in selected:
        if pair.name not in seen:
            seen.add(pair.name)
            unique.append(pair)
    return unique, missing


def run_checks(args: argparse.Namespace, pairs: list[ExamplePair]) -> list[PairCheck]:
    output_dir = Path(args.output_dir) if args.output_dir else PAIRS_DIR / "outputs"
    checks: list[PairCheck] = []
    modules = ",".join(parse_csv(args.modules) or DEFAULT_MODULES)
    print(f"modules={modules} llm={args.llm_backend} pairs={len(pairs)}")
    with _keep_spelling_model(), tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        for pair in pairs:
            config = config_from_args(args)
            if args.debug_json:
                config.debug_json = str(output_dir / f"{pair.name}.debug.json")
            check = check_pair(
                pair, config, output_dir, limit=args.limit, tmpdir=tmpdir,
                show_failing=args.show_failing,
            )
            checks.append(check)
            _print_row(check)
            _print_failures(check)
    return checks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="append", default=None,
                        help="only check this pair (repeatable)")
    parser.add_argument("--benchmark", action="store_true",
                        help="check only the combined benchmark pair")
    parser.add_argument("--list", action="store_true", help="list pairs and exit")
    parser.add_argument("--no-build", action="store_true",
                        help="reuse examples/pairs/manifest.json without rebuilding")
    parser.add_argument("--pairs-dir", default=str(PAIRS_DIR))
    parser.add_argument("--limit", type=int, default=0,
                        help="check only the first N sentences of each pair")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--llm-backend",
                        choices=("auto", "openrouter", "routerai", "chat", "none"),
                        default="none")
    parser.add_argument("--budget-usd", type=float, default=0.05)
    parser.add_argument("--modules", default=",".join(DEFAULT_MODULES))
    parser.add_argument("--disable", default=None)
    parser.add_argument("--punct-labels", default=",".join(DEFAULT_PUNCT_LABELS))
    parser.add_argument("--t-ins", type=float, default=0.60)
    parser.add_argument("--t-del", type=float, default=0.85)
    parser.add_argument("--t-rep", type=float, default=0.85)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--weights-url", default=None)
    parser.add_argument("--extra-dict", default=None,
                        help="optional UTF-8 Russian word list (one word per line)")
    parser.add_argument("--debug-json", action="store_true",
                        help="write <pair>.debug.json next to each output")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--show-failing", type=int, default=3,
                        help="print up to N failing sentences per pair")
    parser.add_argument("--json-out", default=None,
                        help="write the summary as JSON to this path")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.extra_dict:
        os.environ["GRAMMOPHONE_EXTRA_DICT"] = args.extra_dict
    pairs_dir = Path(args.pairs_dir)
    try:
        if args.no_build:
            pairs = load_pairs(pairs_dir)
        else:
            pairs = build_pairs(pairs_dir)
        benchmark = load_benchmark(pairs_dir)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.benchmark:
        if benchmark is None:
            print("error: no benchmark pair available", file=sys.stderr)
            return 2
        pairs = [benchmark]
    elif args.pair:
        all_pairs = list(pairs)
        if benchmark is not None:
            all_pairs.append(benchmark)
        pairs, missing = select_pairs(all_pairs, args.pair)
        if missing:
            available = ", ".join(pair.name for pair in all_pairs)
            print(
                f"error: unknown pair(s): {', '.join(missing)}; "
                f"available: {available}",
                file=sys.stderr,
            )
            return 2
    if not pairs:
        print("no example pairs selected", file=sys.stderr)
        return 2
    if args.list:
        listed = list(pairs)
        if benchmark is not None and not args.benchmark and not args.pair:
            listed.append(benchmark)
        for pair in listed:
            gold = read_m2(pair.gold_path)
            edits = sum(len(sent.edits) for sent in gold)
            note = f"  [{pair.note}]" if pair.note else ""
            print(
                f"{pair.name}: {len(gold)} sentences, {edits} gold edits, "
                f"input={pair.input_path}, gold={pair.gold_path}{note}"
            )
        return 0
    checks = run_checks(args, pairs)
    cleared_pairs = sum(1 for check in checks if check.all_clear)
    total_sents = sum(check.sentences for check in checks)
    exact_sents = sum(check.exact for check in checks)
    residual = sum(check.residual_errors for check in checks)
    all_clear = cleared_pairs == len(checks)
    print(
        f"\n{cleared_pairs}/{len(checks)} pairs cleared, "
        f"{exact_sents}/{total_sents} sentences exact, "
        f"{residual} residual edits -> "
        f"{'ALL CLEARED' if all_clear else 'NOT CLEARED'}"
    )
    modules_enabled = set(parse_csv(args.modules) or DEFAULT_MODULES)
    if not all_clear and "spelling" not in modules_enabled:
        print(
            "hint: spelling module is disabled; these examples are mostly "
            "spelling corruptions. Use --modules spelling,rules or omit "
            "--modules."
        )
    if args.json_out:
        payload: dict[str, Any] = {
            "all_cleared": all_clear,
            "pairs_cleared": cleared_pairs,
            "pairs_total": len(checks),
            "sentences_exact": exact_sents,
            "sentences_total": total_sents,
            "residual_edits": residual,
            "pairs": [
                {
                    "name": c.name,
                    "cleared": c.all_clear,
                    "sentences": c.sentences,
                    "exact": c.exact,
                    "baseline_errors": c.baseline_errors,
                    "residual_errors": c.residual_errors,
                    "seconds": round(c.seconds, 3),
                    "note": c.note,
                    "error": c.error,
                }
                for c in checks
            ],
        }
        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if all_clear else 1


if __name__ == "__main__":
    raise SystemExit(main())
