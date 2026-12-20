"""Doctor and probe diagnostics for CLI."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from grammophone.budget import Budget
from grammophone.config import Config
from grammophone.llm.base import BackendResult, Question
from grammophone.llm.manager import build_backends
from grammophone.logging_utils import get_logger

logger = get_logger(__name__)

SAMPLE_TEXT = "Он сказал что придёт завтра."
SAMPLE_QUESTIONS = [
    Question(
        qid="q0",
        instructions="Choose the punctuation after 'сказал'.",
        criteria={"keep": "keep original", "alt0": "insert comma"},
    )
]


def _print_result(result: BackendResult, prefix: str = "") -> None:
    status = result.status_code if result.status_code is not None else "n/a"
    print(f"{prefix}HTTP status: {status}")
    print(f"{prefix}STATE_KEY: {result.state_key or 'n/a'}")
    raw = result.raw_json
    if raw is None:
        raw = result.raw_text
    try:
        raw_text = json.dumps(raw, ensure_ascii=False)
    except (TypeError, ValueError):
        raw_text = str(raw)
    print(f"{prefix}RAW JSON: {raw_text}")
    parsed = {k: {"choice": v[0], "confidence": v[1]} for k, v in result.answers.items()}
    print(f"{prefix}PARSED: {json.dumps(parsed, ensure_ascii=False)}")


def _ask_with_budget(
    backend: Any, budget: Budget
) -> tuple[BackendResult, bool]:
    est_tokens = budget.estimate_tokens(
        [SAMPLE_TEXT]
        + [q.instructions for q in SAMPLE_QUESTIONS]
        + [json.dumps(q.criteria) for q in SAMPLE_QUESTIONS]
    )
    if not budget.can_afford(backend.name, est_tokens):
        return BackendResult(
            ok=False, status_code=None, error="budget cap reached", error_kind="budget"
        ), False
    try:
        result = backend.ask(SAMPLE_TEXT, SAMPLE_QUESTIONS)
    except Exception as exc:  # noqa: BLE001
        result = BackendResult(ok=False, error=str(exc), error_kind="network")
    tokens = (
        result.usage_input_tokens
        if result.usage_input_tokens is not None
        else est_tokens
    )
    budget.charge(backend.name, tokens, 0)
    return result, True


def _versions() -> str:
    parts = []
    try:
        from grammophone import __version__

        parts.append(f"grammophone={__version__}")
    except Exception:  # noqa: BLE001
        pass
    parts.append(f"python={sys.version.split()[0]}")
    for name in ("torch", "transformers", "stanza", "pymorphy3", "razdel"):
        try:
            module = __import__(name)
            parts.append(f"{name}={getattr(module, '__version__', '?')}")
        except Exception:  # noqa: BLE001
            parts.append(f"{name}=missing")
    return ", ".join(parts)


def _gpu_line() -> tuple[bool, str]:
    try:
        import torch

        if not torch.cuda.is_available():
            return True, "CUDA unavailable; CPU mode"
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        return True, (
            f"{props.name}, VRAM total={total / 1e9:.1f}GB "
            f"free={free / 1e9:.1f}GB"
        )
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def run_doctor(config: Config) -> int:
    """Print PASS/FAIL diagnostics; never raises."""

    print("[PASS] versions: " + _versions())
    gpu_ok, gpu_msg = _gpu_line()
    print(f"[{'PASS' if gpu_ok else 'FAIL'}] gpu/vram: {gpu_msg}")

    try:
        from grammophone import weights

        wdir = weights.ensure_weights(
            weights_dir=config.weights_dir, weights_url=config.weights_url
        )
        if wdir is not None:
            print(f"[PASS] punct weights: {wdir}")
        else:
            print("[FAIL] punct weights: not found or not configured")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] punct weights: {exc}")

    try:
        from grammophone.modules import context

        pipeline = context.get_stanza_pipeline(config.device)
        print(
            "[PASS] stanza: loaded"
            if pipeline is not None
            else "[FAIL] stanza: unavailable"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] stanza: {exc}")

    budget = Budget(config.budget_usd)
    for name in ("openrouter", "routerai", "chat"):
        try:
            backends = build_backends(name)
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] llm {name}: {exc}")
            continue
        if not backends:
            env_hint = {
                "openrouter": "OPENROUTER_API_KEY",
                "routerai": "ROUTERAI_API_KEY",
                "chat": "GRAMMOPHONE_CHAT_MODEL or GRAMMOPHONE_CHAT_BASE_URL + GRAMMOPHONE_CHAT_API_KEY",
            }[name]
            print(f"[FAIL] llm {name}: not configured ({env_hint} missing)")
            continue
        backend = backends[0]
        result, attempted = _ask_with_budget(backend, budget)
        if not attempted:
            print(f"[FAIL] llm {name}: skipped (budget cap)")
            continue
        ok = result.ok and result.status_code is not None
        print(f"[{'PASS' if ok else 'FAIL'}] llm {name}:")
        _print_result(result, prefix="  ")
    print(f"LLM cost estimate: ${budget.spent_usd:.6f}")
    return 0


def run_probe(config: Config) -> int:
    """Send one sample question to each configured backend and print details."""

    backends = build_backends(config.llm_backend)
    if not backends:
        print("no configured LLM backends (local-only mode)")
        return 0
    budget = Budget(config.budget_usd)
    for backend in backends:
        print(f"=== {backend.name} ===")
        result, attempted = _ask_with_budget(backend, budget)
        if not attempted:
            print("Skipped: budget cap reached")
            continue
        _print_result(result)
        if not result.ok:
            print(f"Error: {result.error}")
    print(f"LLM cost estimate: ${budget.spent_usd:.6f}")
    return 0
