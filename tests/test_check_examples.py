from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from grammophone.config import Config
from grammophone.m2 import apply_edits, detokenize, format_m2, read_m2
from grammophone.types import FRAME_O, Edit, Sentence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import check_examples  # noqa: E402
import example_pairs  # noqa: E402


def _write_json_pair(tmp_path: Path, entries: list[dict], lines: list[str]):
    json_path = tmp_path / "data.json"
    txt_path = tmp_path / "data.txt"
    json_path.write_text(
        json.dumps(entries, ensure_ascii=False), encoding="utf-8"
    )
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, txt_path


def test_select_pairs_accepts_abbreviated_name() -> None:
    pairs = [
        example_pairs.ExamplePair(
            "all_errors_1-100", Path("in.txt"), Path("gold.m2"), "json+txt"
        )
    ]
    selected, missing = check_examples.select_pairs(
        pairs, ["all_errors1-100"]
    )
    assert selected == pairs and missing == []


def test_build_json_pair_connects_text_and_gold_m2(tmp_path: Path) -> None:
    entries = [
        {
            "sentence_id": 1,
            "original": "Привет мир.",
            "corrected": "Превет мир.",
            "errors": [
                {
                    "original": "Привет",
                    "error": "Превет",
                    "type": "unstressed_dict",
                }
            ],
        },
        {
            "sentence_id": 2,
            "original": "Он пришёл домой.",
            "corrected": "Он пришол домой.",
            "errors": [],
        },
    ]
    lines = ["Превет мир.", "Он пришол домой."]
    json_path, txt_path = _write_json_pair(tmp_path, entries, lines)
    pair, note = example_pairs.build_json_pair(
        json_path, txt_path, tmp_path / "pairs", "demo"
    )
    assert note == ""
    assert pair.input_path.read_text(encoding="utf-8").splitlines() == lines
    gold = read_m2(pair.gold_path)
    assert len(gold) == 2
    assert apply_edits(gold[0].tokens, gold[0].edits) == ["Привет", "мир", "."]
    assert gold[0].edits[0].type == "unstressed_dict"
    cleaned_second = apply_edits(gold[1].tokens, gold[1].edits)
    assert cleaned_second == ["Он", "пришёл", "домой", "."]


def test_build_json_pair_salvages_truncated_json(tmp_path: Path) -> None:
    raw = (
        '[{"sentence_id": 1, "original": "Привет мир.", '
        '"corrected": "Превет мир.", "errors": []},'
        '{"sentence_id": 2, "original": "Оборванная строка'
    )
    json_path = tmp_path / "trunc.json"
    txt_path = tmp_path / "trunc.txt"
    json_path.write_text(raw, encoding="utf-8")
    txt_path.write_text("Превет мир.\nОборванная строка\n", encoding="utf-8")
    pair, note = example_pairs.build_json_pair(
        json_path, txt_path, tmp_path / "pairs", "trunc"
    )
    assert "truncated JSON" in note
    assert len(read_m2(pair.gold_path)) == 1


def test_build_benchmark_pair_combines_all_pairs(tmp_path: Path) -> None:
    entries = [
        {
            "sentence_id": 1,
            "original": "Привет мир.",
            "corrected": "Превет мир.",
            "errors": [
                {
                    "original": "Привет",
                    "error": "Превет",
                    "type": "unstressed_dict",
                }
            ],
        }
    ]
    json_path, txt_path = _write_json_pair(
        tmp_path, entries, ["Превет мир."]
    )
    pair, _ = example_pairs.build_json_pair(
        json_path, txt_path, tmp_path / "pairs", "demo"
    )
    combined = example_pairs.build_benchmark_pair(
        [pair], tmp_path / "pairs"
    )
    assert combined.name == example_pairs.BENCHMARK_NAME
    assert combined.input_path.read_text(encoding="utf-8").strip() == "Превет мир."
    gold = read_m2(combined.gold_path)
    assert len(gold) == 1
    assert apply_edits(gold[0].tokens, gold[0].edits) == ["Привет", "мир", "."]


def test_build_m2_pair_extracts_companion_text(tmp_path: Path) -> None:
    m2_path = tmp_path / "source.m2"
    sent = Sentence(
        idx=0,
        text="Он пришол домой.",
        o_tokens=["Он", "пришол", "домой", "."],
        protected_o=set(),
    )
    edit = Edit(
        start=1,
        end=2,
        repl=["пришёл"],
        type="spell",
        source="gold",
        conf=1.0,
        frame=FRAME_O,
    )
    m2_path.write_text(
        format_m2([sent], {0: [edit]}), encoding="utf-8"
    )
    pair = example_pairs.build_m2_pair(m2_path, tmp_path / "pairs", "demo")
    assert pair.input_path.read_text(encoding="utf-8").strip() == "Он пришол домой."
    assert pair.gold_path == m2_path


@pytest.fixture
def stub_local_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "grammophone.modules.context.get_stanza_pipeline",
        lambda device="auto": None,
    )
    monkeypatch.setattr(
        "grammophone.modules.punct.get_model", lambda config: None
    )


def test_check_pair_clears_when_stub_fixes_typo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_local_models
) -> None:
    entries = [
        {
            "sentence_id": 1,
            "original": "Привет мир.",
            "corrected": "Превет мир.",
            "errors": [
                {
                    "original": "Привет",
                    "error": "Превет",
                    "type": "unstressed_dict",
                }
            ],
        }
    ]
    json_path, txt_path = _write_json_pair(
        tmp_path, entries, ["Превет мир."]
    )
    pair, _ = example_pairs.build_json_pair(
        json_path, txt_path, tmp_path / "pairs", "demo"
    )
    monkeypatch.setattr(
        "grammophone.modules.spelling.sage_correct",
        lambda texts: [t.replace("Превет", "Привет") for t in texts],
    )
    config = Config(
        modules=("spelling",), llm_backend="none", output_format="both"
    )
    check = check_examples.check_pair(pair, config, tmp_path / "out")
    assert check.all_clear
    assert check.sentences == 1 and check.exact == 1
    assert check.baseline_errors == 1 and check.residual_errors == 0
    assert check.failures == []


def test_check_pair_reports_remaining_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_local_models
) -> None:
    entries = [
        {
            "sentence_id": 1,
            "original": "Привет мир.",
            "corrected": "Превет мир.",
            "errors": [],
        }
    ]
    json_path, txt_path = _write_json_pair(
        tmp_path, entries, ["Превет мир."]
    )
    pair, _ = example_pairs.build_json_pair(
        json_path, txt_path, tmp_path / "pairs", "demo"
    )
    monkeypatch.setattr(
        "grammophone.modules.spelling.sage_correct",
        lambda texts: list(texts),
    )
    config = Config(
        modules=("spelling",), llm_backend="none", output_format="both"
    )
    check = check_examples.check_pair(
        pair, config, tmp_path / "out", show_failing=1
    )
    assert not check.all_clear
    assert check.exact == 0
    assert check.residual_errors == 1
    assert check.failures and check.failures[0].actual == detokenize(
        ["Превет", "мир", "."]
    )
