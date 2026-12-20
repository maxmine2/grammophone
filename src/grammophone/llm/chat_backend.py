"""Optional OpenAI-compatible chat-completions backend."""

from __future__ import annotations

import json
import re
from typing import Any

import requests

from grammophone.llm.base import BackendResult, Question
from grammophone.llm.decisions_backend import extract_input_tokens, parse_response
from grammophone.logging_utils import get_logger

logger = get_logger(__name__)

REASONING_OFF = {"enabled": False}


def parse_json_loose(text: str) -> Any:
    """Parse JSON from plain, fenced, or linted-around content."""

    if not text:
        return None
    candidate = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.S | re.I)
    if fence:
        candidate = fence.group(1).strip()
    try:
        return json.loads(candidate)
    except (ValueError, TypeError):
        pass
    decoder = json.JSONDecoder()
    for idx, char in enumerate(candidate):
        if char in "{[":
            try:
                value, _end = decoder.raw_decode(candidate[idx:])
                return value
            except ValueError:
                continue
    return None


def build_chat_prompt(state_text: str, questions: list[Question]) -> str:
    blocks = []
    for question in questions:
        criteria = "\n".join(
            f"- {key}: {value}" for key, value in question.criteria.items()
        )
        blocks.append(
            f"Question id {question.qid}: {question.instructions}\n"
            f"Criteria:\n{criteria}"
        )
    body = "\n\n".join(blocks)
    return (
        "Sentence(s):\n"
        f"{state_text}\n\n"
        f"Questions:\n{body}\n\n"
        "Return only a JSON object mapping each question id to "
        '{"choice": "<option_id>", "confidence": 0.0}.'
    )


class ChatBackend:
    """OpenAI-compatible /chat/completions backend (last resort)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        path: str = "/chat/completions",
        timeout: float = 30.0,
        name: str = "chat",
        reasoning: dict[str, Any] | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.path = path if path.startswith("/") else "/" + path
        self.timeout = timeout
        self.reasoning = dict(reasoning) if reasoning else None
        self.thinking = dict(thinking) if thinking else None
        self._logged_parse_failure = False

    def _url(self) -> str:
        return self.base_url + self.path

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, body: dict[str, Any]) -> Any:
        return requests.post(
            self._url(),
            headers=self._headers(),
            json=body,
            timeout=self.timeout,
        )

    def ask(
        self, state_text: str, questions: list[Question], timeout: float | None = None
    ) -> BackendResult:
        messages = [
            {
                "role": "system",
                "content": "You are a careful Russian grammar judge. "
                "Return only valid JSON.",
            },
            {"role": "user", "content": build_chat_prompt(state_text, questions)},
        ]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning is not None:
            body["reasoning"] = dict(self.reasoning)
        if self.thinking is not None:
            body["thinking"] = dict(self.thinking)
        try:
            response = self._post(body)
            status = getattr(response, "status_code", None)
            raw_text = getattr(response, "text", "") or ""
            if status == 400:
                lower = raw_text.lower()
                retry_body = dict(body)
                changed = False
                if "response_format" in lower and "response_format" in retry_body:
                    retry_body.pop("response_format")
                    changed = True
                if any(
                    token in lower
                    for token in (
                        "reasoning",
                        "thinking",
                        "between_tools",
                        "unknown field",
                    )
                ):
                    for key in ("reasoning", "thinking"):
                        if key in retry_body:
                            retry_body.pop(key)
                            changed = True
                if changed:
                    response = self._post(retry_body)
                    status = getattr(response, "status_code", None)
                    raw_text = getattr(response, "text", "") or ""
        except requests.RequestException as exc:
            return BackendResult(ok=False, error_kind="network", error=str(exc))
        if status is None or status < 200 or status >= 300:
            return BackendResult(
                ok=False,
                status_code=status,
                raw_text=raw_text,
                error=f"HTTP {status}",
                error_kind="http",
            )
        try:
            payload = response.json()
        except Exception:  # noqa: BLE001
            payload = None
        content: Any = None
        if isinstance(payload, dict):
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
                content = message.get("content") if isinstance(message, dict) else None
        parsed = parse_json_loose(content) if isinstance(content, str) else None
        qids = [q.qid for q in questions]
        option_ids = {q.qid: set(q.criteria) for q in questions}
        answers = (
            parse_response(parsed, qids, option_ids)
            if parsed is not None
            else {qid: (None, 0.0) for qid in qids}
        )
        if parsed is None or any(answers[qid][0] is None for qid in qids):
            if not self._logged_parse_failure:
                raw = content if isinstance(content, str) else (raw_text or str(payload))
                logger.warning(
                    "Chat response parse failure (%s): raw=%s",
                    self.name,
                    str(raw)[:800],
                )
                self._logged_parse_failure = True
        return BackendResult(
            ok=True,
            status_code=status,
            raw_json=payload,
            raw_text=raw_text,
            answers=answers,
            usage_input_tokens=extract_input_tokens(payload),
        )
