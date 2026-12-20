from __future__ import annotations

import json

import pytest

from grammophone.budget import Budget, price_for
from grammophone.config import Config
from grammophone.llm import decisions_backend
from grammophone.llm.arbiter import arbitrate_spans
from grammophone.llm.base import Question
from grammophone.llm.chat_backend import ChatBackend, parse_json_loose
from grammophone.llm.decisions_backend import DecisionsBackend, parse_response
from grammophone.llm.manager import AskResult, LLMManager, build_manager
from grammophone.types import Span

QUESTIONS = [
    Question(
        qid="q0",
        instructions="Choose punctuation after 'сказал'.",
        criteria={"keep": "keep", "alt0": "insert comma"},
    )
]


class _Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text if text else (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def test_parse_response_four_fixture_shapes() -> None:
    qids = ["q0"]
    options = {"q0": {"keep", "alt0"}}
    assert parse_response({"q0": "alt0"}, qids, options)["q0"][0] == "alt0"
    choice = parse_response(
        {"answers": {"q0": {"choice": "keep", "confidence": 0.8}}},
        qids,
        options,
    )
    assert choice["q0"][0] == "keep"
    assert choice["q0"][1] == pytest.approx(0.8)
    prob = parse_response(
        {"questions": {"q0": {"keep": 0.2, "alt0": 0.8}}}, qids, options
    )
    assert prob["q0"][0] == "alt0"
    assert prob["q0"][1] == pytest.approx(0.8)
    scores = parse_response(
        {"results": {"q0": [{"label": "keep", "score": 0.3}, {"label": "alt0", "score": 0.7}]}},
        qids,
        options,
    )
    assert scores["q0"][0] == "alt0"
    assert scores["q0"][1] == pytest.approx(0.7)


def test_decisions_state_key_accepted(monkeypatch, caplog) -> None:
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "body": json})
        return _Resp(200, {"q0": {"choice": "alt0", "confidence": 0.9}})

    monkeypatch.setattr(decisions_backend.requests, "post", fake_post)
    backend = DecisionsBackend(
        "openrouter", "https://example.test/api/v1", "key", "model"
    )
    result = backend.ask("Он сказал что придёт завтра.", QUESTIONS)
    assert result.ok and result.status_code == 200
    assert result.state_key == "state"
    assert backend.state_key == "state"
    assert calls[0]["body"]["state"] == "Он сказал что придёт завтра."
    assert "input" not in calls[0]["body"]
    assert result.answers["q0"][0] == "alt0"
    assert result.answers["q0"][1] == pytest.approx(0.9)


def test_decisions_state_key_retries_with_input(monkeypatch) -> None:
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        if "state" in json:
            return _Resp(400, None, "Unknown field: state")
        return _Resp(200, {"q0": {"choice": "alt0", "confidence": 0.8}})

    monkeypatch.setattr(decisions_backend.requests, "post", fake_post)
    backend = DecisionsBackend("openrouter", "https://example.test", "k", "m")
    result = backend.ask("sentence", QUESTIONS)
    assert result.ok
    assert result.state_key == "input"
    assert backend.state_key == "input"
    assert len(calls) == 2
    assert "state" in calls[0] and "input" in calls[1]
    calls.clear()
    result2 = backend.ask("sentence2", QUESTIONS)
    assert result2.ok and result2.state_key == "input"
    assert len(calls) == 1 and "input" in calls[0]


def test_openrouter_402_failover_to_routerai(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("ROUTERAI_API_KEY", "ra-key")
    monkeypatch.setenv("GRAMMOPHONE_ROUTERAI_BASE_URL", "https://routerai.test/api/v1")
    monkeypatch.delenv("GRAMMOPHONE_CHAT_MODEL", raising=False)
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        if "openrouter" in url or "example" in url:
            return _Resp(402, None, "Payment required")
        return _Resp(200, {"q0": {"choice": "alt0", "confidence": 0.85}})

    monkeypatch.setattr(decisions_backend.requests, "post", fake_post)
    manager = build_manager("auto")
    result = manager.ask("sentence", QUESTIONS)
    assert result.ok
    assert result.backend == "routerai"
    assert "openrouter" in manager.dead
    assert len(calls) == 2
    result2 = manager.ask("sentence2", QUESTIONS)
    assert result2.ok and result2.backend == "routerai"
    assert len(calls) == 3


def test_decisions_404_failover_to_chat(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.delenv("ROUTERAI_API_KEY", raising=False)
    monkeypatch.setenv("GRAMMOPHONE_CHAT_MODEL", "gpt-test")
    monkeypatch.setenv("GRAMMOPHONE_CHAT_BASE_URL", "https://chat.test/v1")
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        if "openrouter" in url:
            return _Resp(404, None, "not found")
        content = '```json\n{"q0": {"choice": "alt0", "confidence": 0.7}}\n```'
        return _Resp(200, {"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr(decisions_backend.requests, "post", fake_post)
    manager = build_manager("auto")
    result = manager.ask("sentence", QUESTIONS)
    assert result.ok
    assert result.backend == "chat"
    assert "openrouter" in manager.dead
    assert result.answers["q0"][0] == "alt0"
    assert result.answers["q0"][1] == pytest.approx(0.7)


def test_chat_default_model_is_haiku(monkeypatch) -> None:
    for key in (
        "OPENROUTER_API_KEY",
        "ROUTERAI_API_KEY",
        "GRAMMOPHONE_ROUTERAI_BASE_URL",
        "GRAMMOPHONE_CHAT_MODEL",
        "GRAMMOPHONE_CHAT_BASE_URL",
        "GRAMMOPHONE_CHAT_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    assert not [b for b in build_manager("auto").backends if b.name == "chat"]
    monkeypatch.setenv("GRAMMOPHONE_CHAT_BASE_URL", "https://chat.test/v1")
    monkeypatch.setenv("GRAMMOPHONE_CHAT_API_KEY", "key")
    backends = build_manager("chat").backends
    assert len(backends) == 1
    assert backends[0].model == "anthropic/claude-haiku-5.5"
    monkeypatch.delenv("GRAMMOPHONE_CHAT_BASE_URL")
    monkeypatch.delenv("GRAMMOPHONE_CHAT_API_KEY")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    chat = next(b for b in build_manager("auto").backends if b.name == "chat")
    assert chat.model == "anthropic/claude-haiku-5.5"
    assert chat.base_url == "https://openrouter.ai/api/v1"
    assert chat.api_key == "or-key"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("ROUTERAI_API_KEY", "ra-key")
    chat = next(b for b in build_manager("auto").backends if b.name == "chat")
    assert chat.model == "anthropic/claude-haiku-5.5"
    assert chat.base_url == "https://routerai.ru/api/v1"
    assert chat.api_key == "ra-key"


def test_haiku_chat_disables_reasoning(monkeypatch) -> None:
    for key in (
        "OPENROUTER_API_KEY",
        "ROUTERAI_API_KEY",
        "GRAMMOPHONE_ROUTERAI_BASE_URL",
        "GRAMMOPHONE_CHAT_MODEL",
        "GRAMMOPHONE_CHAT_BASE_URL",
        "GRAMMOPHONE_CHAT_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        if "reasoning" in json or "thinking" in json:
            return _Resp(
                400,
                None,
                'Thinking.type: "between_tools" is not supported on the provider',
            )
        content = '{"q0": {"choice": "alt0", "confidence": 0.7}}'
        return _Resp(200, {"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr("grammophone.llm.chat_backend.requests.post", fake_post)
    backend = build_manager("chat").backends[0]
    result = backend.ask("sentence", QUESTIONS)
    assert result.ok
    assert calls[0]["reasoning"] == {"enabled": False}
    assert "reasoning" not in calls[1] and "thinking" not in calls[1]
    assert result.answers["q0"][0] == "alt0"

    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("ROUTERAI_API_KEY", "ra-key")
    calls.clear()
    router_chat = build_manager("chat").backends[0]
    assert router_chat.thinking == {"type": "disabled"}
    result = router_chat.ask("sentence", QUESTIONS)
    assert result.ok
    assert calls[0]["thinking"] == {"type": "disabled"}
    assert "reasoning" not in calls[0]
    assert "thinking" not in calls[1]
    assert result.answers["q0"][0] == "alt0"


def test_chat_response_format_retry_and_fenced_garbage(monkeypatch) -> None:
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json)
        if "response_format" in json:
            return _Resp(400, None, "response_format is not supported")
        content = 'Sure, here you go: {"q0": {"choice": "alt0", "confidence": 0.6}} thanks'
        return _Resp(
            200,
            {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 20},
            },
        )

    monkeypatch.setattr("grammophone.llm.chat_backend.requests.post", fake_post)
    backend = ChatBackend("https://chat.test/v1", "k", "m")
    result = backend.ask("sentence", QUESTIONS)
    assert result.ok
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]
    assert result.answers["q0"][0] == "alt0"
    assert result.usage_input_tokens == 20


def test_parse_json_loose_variants() -> None:
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_loose('prefix {"a": [1, 2]} suffix') == {"a": [1, 2]}
    assert parse_json_loose("not json at all") is None


def test_both_backends_dead_goes_local_only(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("ROUTERAI_API_KEY", "ra-key")
    monkeypatch.delenv("GRAMMOPHONE_CHAT_MODEL", raising=False)
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(url)
        return _Resp(401, None, "unauthorized")

    monkeypatch.setattr(decisions_backend.requests, "post", fake_post)
    manager = build_manager("auto")
    result = manager.ask("sentence", QUESTIONS)
    assert result.ok is False
    assert result.status == "local-only"
    assert manager.dead == {"openrouter", "routerai", "chat"}
    calls_before = len(calls)
    result2 = manager.ask("sentence2", QUESTIONS)
    assert result2.status == "local-only"
    assert len(calls) == calls_before


def test_budget_cap_and_estimate_skips(monkeypatch) -> None:
    monkeypatch.setenv("GRAMMOPHONE_PRICE_IN_FAKE", "100.0")
    assert price_for("fake")[0] == pytest.approx(100.0)

    class RecordingBackend:
        name = "fake"
        calls = 0

        def ask(self, state_text, questions):
            RecordingBackend.calls += 1
            raise AssertionError("should not be called")

    budget = Budget(cap_usd=1e-9, prices={"fake": (100.0, 0.0)})
    manager = LLMManager([RecordingBackend()])
    result = manager.ask("x" * 1000, QUESTIONS, budget)
    assert result.status == "skipped-budget"
    assert RecordingBackend.calls == 0
    assert budget.spent_usd == 0.0

    small = Budget(cap_usd=1.0, prices={"fake": (10.0, 0.0)})
    cost = small.charge("fake", 2000, 0)
    assert cost == pytest.approx(0.02)
    assert small.spent_usd == pytest.approx(0.02)
    assert Budget(cap_usd=0.01, prices={"fake": (10.0, 0.0)}).charge("fake", 2000) == pytest.approx(0.01)



