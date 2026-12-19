"""Decisions-API backend with STATE_KEY auto-detection and response parsing."""

from __future__ import annotations

import json
from typing import Any

import requests

from grammophone.llm.base import BackendResult, Question
from grammophone.logging_utils import get_logger

logger = get_logger(__name__)

STATE_KEYWORDS = ("state", "input", "required", "unknown field")
_CONF_KEYS = ("confidence", "conf", "probability", "prob", "score")
_SCORE_CONTAINERS = ("scores", "probabilities", "options", "choices")


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _confidence_in_dict(value: dict[str, Any]) -> float:
    for key in _CONF_KEYS:
        if key in value:
            num = _as_float(value[key])
            if num is not None:
                return num
    return 1.0


def _extract_answer(
    value: Any, allowed: set[str]
) -> tuple[str | None, float]:
    if isinstance(value, str):
        choice = value.strip()
        if not allowed or choice in allowed:
            return choice, 1.0
        return None, 0.0
    if isinstance(value, dict):
        for key in ("choice", "value", "answer", "selected", "label"):
            if key in value:
                inner = value[key]
                if isinstance(inner, str):
                    if not allowed or inner.strip() in allowed:
                        return inner.strip(), _confidence_in_dict(value)
                else:
                    ans = _extract_answer(inner, allowed)
                    if ans[0] is not None:
                        return ans[0], _confidence_in_dict(value)
        for container in _SCORE_CONTAINERS:
            if container in value and isinstance(value[container], (dict, list)):
                ans = _extract_answer(value[container], allowed)
                if ans[0] is not None:
                    return ans
        numeric: list[tuple[str, float]] = []
        for key, raw in value.items():
            label = str(key)
            score = _as_float(raw)
            if score is None:
                continue
            if allowed and label not in allowed:
                continue
            numeric.append((label, score))
        if numeric:
            best = max(numeric, key=lambda item: item[1])
            return best[0], best[1]
        return None, 0.0
    if isinstance(value, list):
        candidates: list[tuple[str, float]] = []
        for item in value:
            if isinstance(item, dict):
                label = None
                for key in ("label", "id", "choice", "answer", "value"):
                    if isinstance(item.get(key), str):
                        label = item[key]
                        break
                if label is None:
                    continue
                if allowed and label not in allowed:
                    continue
                score = _confidence_in_dict(item)
                candidates.append((label, score))
            elif isinstance(item, str):
                if not allowed or item in allowed:
                    candidates.append((item, 1.0))
        if candidates:
            return max(candidates, key=lambda item: item[1])
        return None, 0.0
    return None, 0.0


def _search_qid(
    node: Any, qid: str, allowed: set[str]
) -> tuple[str | None, float]:
    if isinstance(node, dict):
        if qid in node:
            answer = _extract_answer(node[qid], allowed)
            if answer[0] is not None:
                return answer
        for value in node.values():
            answer = _search_qid(value, qid, allowed)
            if answer[0] is not None:
                return answer
    elif isinstance(node, list):
        for item in node:
            answer = _search_qid(item, qid, allowed)
            if answer[0] is not None:
                return answer
    return None, 0.0


def parse_response(
    payload: Any,
    qids: list[str],
    option_ids: Any,
) -> dict[str, tuple[str | None, float]]:
    """Recursively extract chosen option id and confidence per qid."""

    result: dict[str, tuple[str | None, float]] = {}
    for qid in qids:
        if isinstance(option_ids, dict):
            allowed = {str(x) for x in option_ids.get(qid, [])}
        else:
            allowed = {str(x) for x in option_ids}
        try:
            choice, conf = _search_qid(payload, qid, allowed)
        except Exception:  # noqa: BLE001
            choice, conf = None, 0.0
        result[qid] = (choice, conf) if choice is not None else (None, 0.0)
    return result


def extract_input_tokens(payload: Any) -> int | None:
    """Find prompt/input token usage recursively in a response payload."""

    keys = ("prompt_tokens", "input_tokens", "inputTokens", "promptTokens")

    def walk(node: Any) -> int | None:
        if isinstance(node, dict):
            for key in keys:
                val = node.get(key)
                if isinstance(val, int) and not isinstance(val, bool):
                    return val
            for value in node.values():
                found = walk(value)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = walk(item)
                if found is not None:
                    return found
        return None

    return walk(payload)


class DecisionsBackend:
    """POST {base_url}{path} with choices; failover-friendly result object."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        path: str = "/decisions",
        timeout: float = 30.0,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.path = path if path.startswith("/") else "/" + path
        self.timeout = timeout
        self.state_key: str | None = None
        self._logged_parse_failure = False
        self._logged_working_key = False

    def _url(self) -> str:
        return self.base_url + self.path

    def _body(
        self, state_key: str, state_text: str, questions: list[Question]
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            state_key: state_text,
            "questions": {
                q.qid: {
                    "type": "choice",
                    "instructions": q.instructions,
                    "criteria": q.criteria,
                }
                for q in questions
            },
        }

    def _request_once(
        self,
        state_key: str,
        state_text: str,
        questions: list[Question],
        headers: dict[str, str],
    ) -> BackendResult:
        try:
            response = requests.post(
                self._url(),
                headers=headers,
                json=self._body(state_key, state_text, questions),
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            return BackendResult(ok=False, error_kind="network", error=str(exc))
        status = getattr(response, "status_code", None)
        raw_text = getattr(response, "text", "") or ""
        if status is None or status < 200 or status >= 300:
            return BackendResult(
                ok=False,
                status_code=status,
                state_key=state_key,
                raw_text=raw_text,
                error=f"HTTP {status}",
                error_kind="http",
            )
        payload: Any = None
        try:
            payload = response.json()
        except Exception:  # noqa: BLE001
            payload = None
        qids = [q.qid for q in questions]
        option_ids = {q.qid: set(q.criteria) for q in questions}
        answers = (
            parse_response(payload, qids, option_ids)
            if payload is not None
            else {qid: (None, 0.0) for qid in qids}
        )
        if payload is None or any(answers[qid][0] is None for qid in qids):
            if not self._logged_parse_failure:
                raw = raw_text or json.dumps(payload, ensure_ascii=False)
                logger.warning(
                    "LLM response parse failure (%s): raw=%s",
                    self.name,
                    raw[:800],
                )
                self._logged_parse_failure = True
        return BackendResult(
            ok=True,
            status_code=status,
            state_key=state_key,
            raw_json=payload,
            raw_text=raw_text,
            answers=answers,
            usage_input_tokens=extract_input_tokens(payload),
        )

    def ask(
        self, state_text: str, questions: list[Question], timeout: float | None = None
    ) -> BackendResult:
        if not self.api_key:
            return BackendResult(
                ok=False, error_kind="local", error="missing API key"
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        key = self.state_key or "state"
        result = self._request_once(key, state_text, questions, headers)
        if not result.ok and result.status_code in {400, 422}:
            error_text = (result.raw_text or result.error or "").lower()
            if any(word in error_text for word in STATE_KEYWORDS):
                other = "input" if key == "state" else "state"
                retry = self._request_once(
                    other, state_text, questions, headers
                )
                if retry.ok:
                    self.state_key = other
                    result = retry
                else:
                    result = retry
        if result.ok:
            self.state_key = result.state_key or key
            if not self._logged_working_key:
                logger.info(
                    "Decisions backend %s: STATE_KEY=%s worked",
                    self.name,
                    self.state_key,
                )
                self._logged_working_key = True
        return result
