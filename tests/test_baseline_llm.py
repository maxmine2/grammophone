from __future__ import annotations

import importlib.util
from pathlib import Path

from grammophone.budget import Budget
from grammophone.types import Sentence
from grammophone.m2 import format_m2


def _load_baseline():
    path = Path(__file__).resolve().parents[1] / "scripts" / "baseline_llm.py"
    spec = importlib.util.spec_from_file_location("gm_baseline_llm", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeChatBackend:
    name = "chat"
    model = "fake"

    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = 0
        self.prompts = []

    def _url(self):
        return "https://chat.test/v1/chat/completions"

    def _headers(self):
        return {"Content-Type": "application/json"}

    def answer(self, paragraph):
        self.calls += 1
        self.prompts.append(paragraph)
        return self.mapping[paragraph], 10, 8


def test_build_baseline_m2_with_fake_responder(
    monkeypatch, tmp_path: Path
) -> None:
    module = _load_baseline()
    backend = _FakeChatBackend({"Он малоко.": "Он молоко."})

    def fake_ask(backend_, paragraph, timeout=60.0):
        corrected, in_tok, out_tok = backend.answer(paragraph)
        return corrected, in_tok, out_tok

    monkeypatch.setattr(module, "ask_chat_correction", fake_ask)
    out = tmp_path / "baseline.m2"
    path, in_tok, out_tok, cost = module.build_baseline_m2(
        "Он малоко.\n", out, Budget(0.05, prices={"chat": (0.1, 0.0)}), backend
    )
    assert path == out
    assert in_tok == 10 and out_tok == 8
    assert cost > 0
    text = out.read_text(encoding="utf-8")
    assert "A 1 2|||llm.baseline|||молоко|||REQUIRED|||-NONE-|||0" in text
    assert backend.calls == 1
    assert "Он малоко." in backend.prompts[0]


def test_disagreement_lines(tmp_path: Path) -> None:
    module = _load_baseline()
    sent = Sentence(idx=0, text="Он сказал что", o_tokens=["Он", "сказал", "что"])
    sys_path = tmp_path / "sys.m2"
    base_path = tmp_path / "base.m2"
    sys_text = format_m2([sent], {0: []})
    base_text = format_m2(
        [sent],
        {
            0: [
                module.Edit(
                    2,
                    2,
                    [","],
                    module.SLUG,
                    module.SLUG,
                    1.0,
                    frame=module.FRAME_O,
                )
            ]
        },
    )
    sys_path.write_text(sys_text, encoding="utf-8")
    base_path.write_text(base_text, encoding="utf-8")
    lines = module.disagreement_lines(sys_path, base_path)
    assert any("only baseline" in line and "2:2" in line for line in lines)
    assert not any("only system" in line for line in lines)
