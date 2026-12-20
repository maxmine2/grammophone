from __future__ import annotations

import json
from pathlib import Path

import pytest

from grammophone.cli import main
from grammophone.llm import decisions_backend


class _Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text if text else (json.dumps(payload) if payload is not None else "")

    def json(self):
        return self._payload


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "OPENROUTER_API_KEY",
        "ROUTERAI_API_KEY",
        "GRAMMOPHONE_CHAT_MODEL",
        "GRAMMOPHONE_CHAT_BASE_URL",
        "GRAMMOPHONE_CHAT_API_KEY",
        "OPENAI_API_KEY",
        "GRAMMOPHONE_WEIGHTS_URL",
        "GRAMMOPHONE_WEIGHTS_DIR",
        "GRAMMOPHONE_WEIGHTS_SHA256",
    ):
        monkeypatch.delenv(key, raising=False)


def test_probe_local_only(capsys, monkeypatch) -> None:
    _clear_llm_env(monkeypatch)
    code = main(["probe", "--llm-backend", "none"])
    assert code == 0
    assert "local-only" in capsys.readouterr().out


def test_probe_openrouter_fake_http(capsys, monkeypatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    monkeypatch.setattr(
        decisions_backend.requests,
        "post",
        lambda url, headers=None, json=None, timeout=None: _Resp(
            200, {"q0": {"choice": "alt0", "confidence": 0.9}}
        ),
    )
    code = main(["probe", "--llm-backend", "openrouter"])
    assert code == 0
    out = capsys.readouterr().out
    assert "HTTP status: 200" in out
    assert "STATE_KEY: state" in out
    assert "RAW JSON" in out
    assert '"choice": "alt0"' in out
    assert "LLM cost estimate:" in out


def test_doctor_prints_pass_fail(capsys, monkeypatch, tmp_path: Path) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    monkeypatch.setattr(
        "grammophone.weights.ensure_weights", lambda **kwargs: tmp_path / "w"
    )
    monkeypatch.setattr(
        "grammophone.modules.context.get_stanza_pipeline",
        lambda device="auto": object(),
    )
    monkeypatch.setattr(
        decisions_backend.requests,
        "post",
        lambda url, headers=None, json=None, timeout=None: _Resp(
            200, {"q0": {"choice": "alt0", "confidence": 0.9}}
        ),
    )
    code = main(["doctor"])
    assert code == 0
    out = capsys.readouterr().out
    assert "[PASS] versions:" in out
    assert "[PASS] punct weights:" in out
    assert "[PASS] stanza:" in out
    assert "[PASS] llm openrouter:" in out
    assert "[FAIL] llm routerai: not configured" in out
    assert "LLM cost estimate:" in out


def test_doctor_without_keys_does_not_fail(
    capsys, monkeypatch, tmp_path: Path
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setattr(
        "grammophone.weights.ensure_weights", lambda **kwargs: None
    )
    monkeypatch.setattr(
        "grammophone.modules.context.get_stanza_pipeline",
        lambda device="auto": None,
    )
    code = main(["doctor"])
    assert code == 0
    out = capsys.readouterr().out
    assert "[FAIL] punct weights:" in out
    assert "[FAIL] stanza:" in out
    assert "[FAIL] llm openrouter: not configured" in out


def test_warmup_prints_each_step(
    capsys, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "grammophone.modules.sage_model.download_sage",
        lambda: {
            "model": "ai-forever/sage-v1.1.0",
            "tokenizer": "ai-forever/FRED-T5-1.7B",
            "model_path": str(tmp_path / "model"),
            "tokenizer_path": str(tmp_path / "tok"),
            "seconds": 0.1,
        },
    )
    monkeypatch.setattr(
        "grammophone.modules.context.get_stanza_pipeline",
        lambda device="auto": object(),
    )
    monkeypatch.setattr(
        "grammophone.weights.ensure_weights",
        lambda **kwargs: tmp_path / "punct",
    )
    code = main(["warmup"])
    assert code == 0
    out = capsys.readouterr().out
    assert "[PASS] SAGE" in out
    assert "[PASS] Stanza ru" in out
    assert "[PASS] punct weights" in out
