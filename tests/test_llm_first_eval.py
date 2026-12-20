from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from grammophone.m2 import read_m2


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "llm_first_eval.py"
    spec = importlib.util.spec_from_file_location("gm_llm_first_eval", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    status_code = 200
    text = ""

    def __init__(self, content: str) -> None:
        self._payload = {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        }

    def json(self):
        return self._payload


def test_ask_routerai_uses_routerai_endpoint_and_prompt(monkeypatch) -> None:
    module = _load_script()
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update(url=url, headers=headers, json=json, timeout=timeout)
        return _FakeResponse("```\nИсправлено.\n```")

    monkeypatch.setattr(module.requests, "post", fake_post)
    content, usage = module.ask_routerai(
        "secret-key", "google/gemini-decision-2", "fix it", "Он малоко."
    )
    assert captured["url"] == "https://routerai.ru/api/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret-key"
    assert captured["json"]["model"] == "google/gemini-decision-2"
    assert captured["json"]["messages"] == [
        {"role": "system", "content": "fix it"},
        {"role": "user", "content": "Он малоко."},
    ]
    assert content == "Исправлено."
    assert usage["prompt_tokens"] == 11


def test_main_runs_pair_and_scores_with_analysis(monkeypatch, tmp_path: Path) -> None:
    module = _load_script()
    calls = []
    expected = {
        "Он сказал что придёт завтра.": "Он сказал, что придёт завтра.",
        "Мы пошли в лес и увидели там много грибов.": (
            "Мы пошли в лес, и увидели там много грибов."
        ),
        "Сайт https://example.com работает, почта test@example.com тоже.": (
            "Сайт https://example.com работает, почта test@example.com тоже."
        ),
        "Сабачий дом, где собака прививается, сегодня закрыт.": (
            "Сабачий дом, где собака прививается, сегодня закрыт."
        ),
    }

    def fake_ask(api_key, model, prompt, sentence, timeout=60.0, max_retries=3):
        calls.append((api_key, model, prompt, sentence))
        return expected[sentence], {"prompt_tokens": 3, "completion_tokens": 2}

    monkeypatch.setattr(module, "ask_routerai", fake_ask)
    code = module.main(
        [
            "--model",
            "test/model",
            "--prompt",
            "fix spelling, punctuation and grammar",
            "--api-key",
            "key",
            "--pair",
            "sample",
            "--out-dir",
            str(tmp_path),
            "--workers",
            "1",
        ]
    )
    assert code == 0
    assert len(calls) == 4
    assert {call[2] for call in calls} == {"fix spelling, punctuation and grammar"}
    pred_paths = list(tmp_path.glob("pred_*.m2"))
    assert len(pred_paths) == 1
    pred = read_m2(pred_paths[0])
    assert len(pred) == 4
    summary_paths = list(tmp_path.glob("summary_*.json"))
    assert len(summary_paths) == 1
    summary = json.loads(summary_paths[0].read_text(encoding="utf-8"))
    assert summary["responses"] == 4
    assert summary["summary"]["overall"]["tp"] == 2
    assert summary["summary"]["overall"]["fn"] == 1
    assert summary["summary"]["overall"]["fp"] == 0
    assert len(list(tmp_path.glob("summary_*.md"))) == 1
    assert pred_paths[0].with_suffix(".txt").is_file()
    records = [
        json.loads(line)
        for line in (tmp_path / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 4
