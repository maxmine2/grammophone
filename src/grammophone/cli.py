"""Command-line interface for grammophone."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from grammophone import __version__
from grammophone.config import (
    Config,
    DEFAULT_MODULES,
    DEFAULT_PUNCT_LABELS,
    parse_csv,
    parse_punct_labels,
)
from grammophone.evaluate import evaluate_files, format_report
from grammophone.logging_utils import get_logger, setup_logging
from grammophone.pipeline import run_pipeline

logger = get_logger(__name__)

SUBCOMMANDS = {"warmup", "doctor", "probe", "eval"}


def build_main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grammophone",
        description="Russian GEC tool: spelling, punctuation, grammar",
    )
    parser.add_argument("input", help="input UTF-8 text file")
    parser.add_argument("-o", "--output", required=True, help="output file path")
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=("m2", "text", "both"),
        default="m2",
        help="output format (default: m2)",
    )
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default="auto"
    )
    parser.add_argument(
        "--llm-backend",
        choices=("auto", "openrouter", "routerai", "chat", "none"),
        default="auto",
    )
    parser.add_argument("--budget-usd", type=float, default=0.05)
    parser.add_argument(
        "--modules",
        default=",".join(DEFAULT_MODULES),
        help="comma-separated modules: spelling,punct,rules",
    )
    parser.add_argument("--disable", default=None, help="comma-separated slugs")
    parser.add_argument(
        "--punct-labels",
        default=",".join(DEFAULT_PUNCT_LABELS),
        help="comma-separated enabled punctuation labels",
    )
    parser.add_argument("--t-ins", type=float, default=0.60)
    parser.add_argument("--t-del", type=float, default=0.85)
    parser.add_argument("--t-rep", type=float, default=0.85)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--weights-url", default=None)
    parser.add_argument("--debug-json", default=None)
    parser.add_argument(
        "--noop-style", choices=("line", "none"), default="line"
    )
    parser.add_argument("--group-sentences", type=int, default=1)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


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
        debug_json=args.debug_json,
        verbose=args.verbose,
        output_format=args.output_format,
        noop_style=args.noop_style,
        group_sentences=max(1, args.group_sentences),
    )


def _run_main(argv: list[str]) -> int:
    parser = build_main_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    config = config_from_args(args)
    try:
        result = run_pipeline(Path(args.input), Path(args.output), config)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"grammophone: {len(result.sentences)} sentences, "
        f"{result.n_edits} edits, cost ${result.llm_cost_usd:.4f}"
    )
    return 0


def _run_eval(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="grammophone eval")
    parser.add_argument("--pred", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--debug-json", default=None)
    args = parser.parse_args(argv)
    setup_logging(False)
    try:
        report = evaluate_files(args.pred, args.gold, args.debug_json)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(format_report(report))
    return 0


def _dir_size(path: Path) -> int:
    try:
        if path.is_file():
            return path.stat().st_size
        if path.is_dir():
            return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    except OSError:
        pass
    return 0


def _run_warmup(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="grammophone warmup")
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--weights-url", default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args(argv)
    setup_logging(False)

    started = time.time()
    try:
        from grammophone.modules.sage_model import download_sage

        info = download_sage()
        size = _dir_size(Path(info["model_path"])) + _dir_size(
            Path(info["tokenizer_path"])
        )
        print(
            f"[PASS] SAGE model={info['model']} tokenizer={info['tokenizer']} "
            f"size={size / 1e9:.2f}GB time={time.time() - started:.1f}s"
        )
        print(f"  model_path={info['model_path']}")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] SAGE: {exc}", file=sys.stderr)

    started = time.time()
    try:
        import os

        from grammophone.modules import context

        pipeline = context.get_stanza_pipeline(args.device)
        if pipeline is None:
            raise RuntimeError("stanza unavailable")
        resources = Path(
            os.environ.get("STANZA_RESOURCES_DIR")
            or (Path.home() / "stanza_resources")
        )
        size = _dir_size(resources)
        size_text = f"{size / 1e6:.1f}MB" if size else "n/a"
        print(
            f"[PASS] Stanza ru size={size_text} time={time.time() - started:.1f}s"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] Stanza: {exc}", file=sys.stderr)

    started = time.time()
    try:
        from grammophone import weights

        found = weights.ensure_weights(
            weights_dir=args.weights_dir, weights_url=args.weights_url
        )
        if found is None:
            print(
                "[FAIL] punct weights: set GRAMMOPHONE_WEIGHTS_URL or --weights-dir",
                file=sys.stderr,
            )
        else:
            size = _dir_size(Path(found))
            print(
                f"[PASS] punct weights path={found} "
                f"size={size / 1e6:.1f}MB time={time.time() - started:.1f}s"
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] punct weights: {exc}", file=sys.stderr)
    return 0


def _run_doctor(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="grammophone doctor")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--llm-backend",
        choices=("auto", "openrouter", "routerai", "chat", "none"),
        default="auto",
    )
    parser.add_argument("--budget-usd", type=float, default=0.05)
    parser.add_argument("--weights-dir", default=None)
    parser.add_argument("--weights-url", default=None)
    args = parser.parse_args(argv)
    setup_logging(False)
    config = Config(
        device=args.device,
        llm_backend=args.llm_backend,
        budget_usd=args.budget_usd,
        weights_dir=args.weights_dir,
        weights_url=args.weights_url,
    )
    from grammophone.llm.diagnostics import run_doctor

    return run_doctor(config)


def _run_probe(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="grammophone probe")
    parser.add_argument(
        "--llm-backend",
        choices=("auto", "openrouter", "routerai", "chat", "none"),
        default="auto",
    )
    parser.add_argument("--budget-usd", type=float, default=0.05)
    args = parser.parse_args(argv)
    setup_logging(False)
    config = Config(llm_backend=args.llm_backend, budget_usd=args.budget_usd)
    from grammophone.llm.diagnostics import run_probe

    return run_probe(config)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in SUBCOMMANDS:
        command, rest = args[0], args[1:]
        if command == "eval":
            return _run_eval(rest)
        if command == "warmup":
            return _run_warmup(rest)
        if command == "doctor":
            return _run_doctor(rest)
        if command == "probe":
            return _run_probe(rest)
    return _run_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
