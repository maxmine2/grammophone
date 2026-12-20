"""LLM backend construction, failover and budgeted requests."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from grammophone.budget import Budget
from grammophone.llm.base import BackendResult, Question
from grammophone.llm.chat_backend import REASONING_OFF, ChatBackend
from grammophone.llm.decisions_backend import DecisionsBackend
from grammophone.logging_utils import get_logger

logger = get_logger(__name__)

DEAD_HTTP_STATUSES = {400, 401, 402, 403, 404}
DEFAULT_CHAT_MODEL = "anthropic/claude-haiku-5.5"


@dataclass
class AskResult:
    ok: bool
    status: str = "ok"
    backend: str | None = None
    status_code: int | None = None
    state_key: str | None = None
    raw_json: Any = None
    raw_text: str = ""
    answers: dict[str, tuple[str | None, float]] = field(default_factory=dict)
    cost_usd: float = 0.0
    error: str = ""


def build_backends(llm_backend: str = "auto") -> list[Any]:
    """Instantiate configured backends; auto uses ordered decisions then chat."""

    mode = (llm_backend or "auto").lower()
    if mode == "none":
        return []
    backends: list[Any] = []
    openrouter_base = "https://openrouter.ai/api/v1"
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        backends.append(
            DecisionsBackend(
                name="openrouter",
                base_url=openrouter_base,
                api_key=openrouter_key,
                model="google/gemini-decision-2",
            )
        )
    routerai_key = os.environ.get("ROUTERAI_API_KEY", "").strip()
    routerai_base = (
        os.environ.get("GRAMMOPHONE_ROUTERAI_BASE_URL")
        or "https://routerai.ru/api/v1"
    )
    if routerai_key:
        # VERIFY: confirm the exact RouterAI decisions model slug in catalog.
        model = (
            os.environ.get("GRAMMOPHONE_ROUTERAI_DECISIONS_MODEL")
            or "google/gemini-decision-2"
        )
        backends.append(
            DecisionsBackend(
                name="routerai",
                base_url=routerai_base,
                api_key=routerai_key,
                model=model,
            )
        )
    chat_model_env = os.environ.get("GRAMMOPHONE_CHAT_MODEL", "").strip()
    chat_base_env = os.environ.get("GRAMMOPHONE_CHAT_BASE_URL", "").strip()
    chat_api_key_env = (
        os.environ.get("GRAMMOPHONE_CHAT_API_KEY") or ""
    ).strip()
    default_chat_base = ""
    default_chat_key = ""
    if openrouter_key:
        default_chat_base = openrouter_base
        default_chat_key = openrouter_key
    elif routerai_key:
        default_chat_base = routerai_base
        default_chat_key = routerai_key
    if chat_model_env or chat_base_env or chat_api_key_env or default_chat_key:
        chat_model = chat_model_env or DEFAULT_CHAT_MODEL
        base_url = (
            chat_base_env or default_chat_base or "https://api.openai.com/v1"
        )
        api_key = (
            chat_api_key_env
            or default_chat_key
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )
        is_haiku = "haiku" in chat_model.lower()
        reasoning = None
        thinking = None
        if is_haiku:
            if "routerai" in base_url.lower():
                thinking = {"type": "disabled"}
            else:
                reasoning = REASONING_OFF
        backends.append(
            ChatBackend(
                base_url=base_url,
                api_key=api_key,
                model=chat_model,
                reasoning=reasoning,
                thinking=thinking,
            )
        )
    if mode == "auto":
        return backends
    return [backend for backend in backends if backend.name == mode]


def build_manager(llm_backend: str = "auto") -> "LLMManager":
    return LLMManager(build_backends(llm_backend))


class LLMManager:
    """Failover across backends with per-run dead marking and budget checks."""

    def __init__(self, backends: list[Any] | None = None) -> None:
        self.backends = list(backends or [])
        self.dead: set[str] = set()
        self.consecutive_failures: dict[str, int] = {}

    @property
    def alive_backends(self) -> list[Any]:
        return [b for b in self.backends if b.name not in self.dead]

    def mark_dead(self, name: str) -> None:
        if name not in self.dead:
            logger.info("LLM backend %s marked dead for this run", name)
        self.dead.add(name)

    def _record_failure(self, backend: Any, result: BackendResult) -> None:
        status = result.status_code
        if result.error_kind == "http" and status in DEAD_HTTP_STATUSES:
            self.mark_dead(backend.name)
            return
        if result.error_kind == "network" or (
            status is not None and status >= 500
        ):
            count = self.consecutive_failures.get(backend.name, 0) + 1
            self.consecutive_failures[backend.name] = count
            if count >= 3:
                self.mark_dead(backend.name)

    def ask(
        self,
        state_text: str,
        questions: list[Question],
        budget: Budget | None = None,
    ) -> AskResult:
        if not questions:
            return AskResult(ok=True, answers={})
        alive = self.alive_backends
        if not alive:
            return AskResult(
                ok=False, status="local-only", error="no live LLM backends"
            )
        est_tokens = 0
        if budget is not None:
            texts = (
                [state_text]
                + [q.instructions for q in questions]
                + [json.dumps(q.criteria, ensure_ascii=False) for q in questions]
            )
            est_tokens = budget.estimate_tokens(texts)
        total_cost = 0.0
        last_error = ""
        for backend in alive:
            if budget is not None and not budget.can_afford(
                backend.name, est_tokens
            ):
                return AskResult(
                    ok=False,
                    status="skipped-budget",
                    backend=backend.name,
                    cost_usd=total_cost,
                    error="budget cap reached",
                )
            try:
                result = backend.ask(state_text, questions)
            except Exception as exc:  # noqa: BLE001 - fail soft
                result = BackendResult(
                    ok=False, error_kind="network", error=str(exc)
                )
            if budget is not None:
                tokens = (
                    result.usage_input_tokens
                    if result.usage_input_tokens is not None
                    else est_tokens
                )
                total_cost += budget.charge(backend.name, tokens, 0)
            if result.ok:
                self.consecutive_failures[backend.name] = 0
                return AskResult(
                    ok=True,
                    status="ok",
                    backend=backend.name,
                    status_code=result.status_code,
                    state_key=result.state_key,
                    raw_json=result.raw_json,
                    raw_text=result.raw_text,
                    answers=result.answers,
                    cost_usd=total_cost,
                )
            last_error = result.error or f"HTTP {result.status_code}"
            self._record_failure(backend, result)
            logger.debug("LLM backend %s failed: %s", backend.name, last_error)
        return AskResult(
            ok=False,
            status="local-only",
            cost_usd=total_cost,
            error=last_error or "all backends failed",
        )
