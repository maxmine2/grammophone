from __future__ import annotations

import importlib.util
from pathlib import Path

from razdel import tokenize

from grammophone.m2 import read_m2


def _load_synthetic_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_synthetic_gold.py"
    spec = importlib.util.spec_from_file_location("gm_make_synthetic", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generate_synthetic_gold(tmp_path: Path) -> None:
    module = _load_synthetic_module()
    text_path, m2_path = module.generate_synthetic(
        count=7,
        seed=42,
        out_text=tmp_path / "synthetic.txt",
        out_m2=tmp_path / "synthetic.gold.m2",
    )
    lines = text_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 7
    parsed = read_m2(m2_path)
    assert len(parsed) == 7
    for line, sent in zip(lines, parsed):
        tokens = [tok.text for tok in tokenize(line) if tok.text]
        assert sent.tokens == tokens
    assert any(sent.edits for sent in parsed)
    first_text = text_path.read_text(encoding="utf-8")
    first_m2 = m2_path.read_text(encoding="utf-8")
    module.generate_synthetic(
        count=7,
        seed=42,
        out_text=text_path,
        out_m2=m2_path,
    )
    assert text_path.read_text(encoding="utf-8") == first_text
    assert m2_path.read_text(encoding="utf-8") == first_m2
