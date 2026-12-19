from __future__ import annotations

from pathlib import Path

import pytest

from grammophone.cli import main
from grammophone.m2 import read_m2
from grammophone.textproc import preprocess, read_text

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample.txt"
GOLD = ROOT / "examples" / "sample.gold.m2"


class _NoPunct:
    def predict(self, words: list[list[str]]) -> list[list[tuple[str, float]]]:
        return [[("O", 0.0) for _ in word_list] for word_list in words]

    def release(self) -> None:
        pass


@pytest.fixture(autouse=True)
def stub_sage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "grammophone.modules.spelling.sage_correct", lambda texts: list(texts)
    )


@pytest.fixture(autouse=True)
def stub_punct(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "grammophone.modules.punct.get_model", lambda config: _NoPunct()
    )


@pytest.fixture(autouse=True)
def stub_stanza(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "grammophone.modules.context.get_stanza_pipeline",
        lambda device="auto": None,
    )


def test_cli_identity_produces_valid_m2(tmp_path: Path, capsys) -> None:
    out = tmp_path / "out.m2"
    code = main([str(SAMPLE), "-o", str(out), "--llm-backend", "none"])
    assert code == 0
    captured = capsys.readouterr()
    assert "cost $" in captured.out
    parsed = read_m2(out)
    expected = preprocess(read_text(SAMPLE))
    assert len(parsed) == len(expected)
    assert parsed[0].tokens == ["Он", "сказал", "что", "придёт", "завтра", "."]
    assert parsed[0].edits == []
    assert "A -1 -1|||noop|||" in out.read_text(encoding="utf-8")


def test_cli_format_both_and_noop_style_none(tmp_path: Path) -> None:
    out = tmp_path / "result.m2"
    code = main(
        [
            str(SAMPLE),
            "-o",
            str(out),
            "--format",
            "both",
            "--noop-style",
            "none",
            "--llm-backend",
            "none",
            "--debug-json",
            str(tmp_path / "debug.json"),
        ]
    )
    assert code == 0
    text_out = tmp_path / "result.txt"
    assert out.exists() and text_out.exists()
    assert (tmp_path / "debug.json").exists()
    m2_text = out.read_text(encoding="utf-8")
    assert "noop" not in m2_text
    lines = text_out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "Он сказал что придёт завтра."
    assert read_m2(out)[0].tokens[0] == "Он"


def test_cli_format_text_direct(tmp_path: Path) -> None:
    out = tmp_path / "out.txt"
    code = main(
        [str(SAMPLE), "-o", str(out), "--format", "text", "--llm-backend", "none"]
    )
    assert code == 0
    content = out.read_text(encoding="utf-8")
    assert content.splitlines()[0] == "Он сказал что придёт завтра."
    assert "," in content.splitlines()[2]


def test_cli_invalid_input_returns_error(tmp_path: Path, capsys) -> None:
    out = tmp_path / "out.m2"
    code = main([str(tmp_path / "missing.txt"), "-o", str(out)])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_eval_command(tmp_path: Path, capsys) -> None:
    out = tmp_path / "out.m2"
    assert main([str(SAMPLE), "-o", str(out), "--llm-backend", "none"]) == 0
    capsys.readouterr()
    code = main(["eval", "--pred", str(out), "--gold", str(GOLD)])
    assert code == 0
    report = capsys.readouterr().out
    assert "Overall:" in report
    assert "punct.comma" in report


def test_cli_stub_spelling_produces_valid_m2_with_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_sage(texts: list[str]) -> list[str]:
        return [text.replace("малоко", "молоко") for text in texts]

    monkeypatch.setattr("grammophone.modules.spelling.sage_correct", fake_sage)
    sample = tmp_path / "input.txt"
    sample.write_text("Я малоко.\n", encoding="utf-8")
    out = tmp_path / "out.m2"
    code = main([str(sample), "-o", str(out), "--llm-backend", "none"])
    assert code == 0
    parsed = read_m2(out)
    assert len(parsed) == 1
    assert parsed[0].tokens == ["Я", "малоко", "."]
    edit = parsed[0].edits[0]
    assert (edit.start, edit.end, edit.repl, edit.type) == (
        1,
        2,
        ["молоко"],
        "spell",
    )


class _CommaPunct:
    def predict(self, words: list[list[str]]) -> list[list[tuple[str, float]]]:
        result = []
        for word_list in words:
            row = []
            for word in word_list:
                if word == "сказал":
                    row.append((",", 0.95))
                else:
                    row.append(("O", 0.0))
            result.append(row)
        return result

    def release(self) -> None:
        pass


def test_cli_stub_punct_produces_comma_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "grammophone.modules.punct.get_model", lambda config: _CommaPunct()
    )
    sample = tmp_path / "input.txt"
    sample.write_text("Он сказал что придёт завтра.\n", encoding="utf-8")
    out = tmp_path / "out.m2"
    code = main([str(sample), "-o", str(out), "--llm-backend", "none"])
    assert code == 0
    parsed = read_m2(out)
    assert len(parsed[0].edits) == 1
    edit = parsed[0].edits[0]
    assert (edit.start, edit.end, edit.repl, edit.type) == (
        2,
        2,
        [","],
        "punct.comma",
    )


def test_cli_disable_punct_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "grammophone.modules.punct.get_model", lambda config: _CommaPunct()
    )
    sample = tmp_path / "input.txt"
    sample.write_text("Он сказал что придёт завтра.\n", encoding="utf-8")
    out = tmp_path / "out.m2"
    code = main(
        [
            str(sample),
            "-o",
            str(out),
            "--llm-backend",
            "none",
            "--disable",
            "punct.comma",
        ]
    )
    assert code == 0
    assert read_m2(out)[0].edits == []


def test_cli_caps_rule_edit(tmp_path: Path) -> None:
    sample = tmp_path / "input.txt"
    sample.write_text("привет мир.\n", encoding="utf-8")
    out = tmp_path / "out.m2"
    code = main([str(sample), "-o", str(out), "--llm-backend", "none"])
    assert code == 0
    edits = read_m2(out)[0].edits
    assert len(edits) == 1
    edit = edits[0]
    assert (edit.start, edit.end, edit.repl, edit.type) == (
        0,
        1,
        ["Привет"],
        "caps.sent_start",
    )


def test_cli_tsya_fallback_edit(tmp_path: Path) -> None:
    sample = tmp_path / "input.txt"
    sample.write_text("Нужно учится.\n", encoding="utf-8")
    out = tmp_path / "out.m2"
    code = main([str(sample), "-o", str(out), "--llm-backend", "none"])
    assert code == 0
    edits = read_m2(out)[0].edits
    assert len(edits) == 1
    edit = edits[0]
    assert (edit.start, edit.end, edit.repl, edit.type) == (
        1,
        2,
        ["учиться"],
        "tsya",
    )
