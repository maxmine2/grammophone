from __future__ import annotations

import hashlib
import importlib.util
import tarfile
from pathlib import Path

import pytest


def _load_pack_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "pack_weights.py"
    spec = importlib.util.spec_from_file_location("gm_pack_weights", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pack_weights_creates_archive_and_sha(tmp_path: Path) -> None:
    module = _load_pack_module()
    source = tmp_path / "src"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    (source / "model.safetensors").write_bytes(b"weights")
    (source / "labels.json").write_text('["O", ","]', encoding="utf-8")
    (source / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "punct.tar.gz"
    digest = module.pack_weights(source, out)
    expected = hashlib.sha256(out.read_bytes()).hexdigest()
    assert digest == expected
    with tarfile.open(out, "r:gz") as tar:
        names = set(tar.getnames())
    assert {
        "config.json",
        "model.safetensors",
        "labels.json",
        "tokenizer_config.json",
    } <= names


def test_pack_weights_missing_required(tmp_path: Path) -> None:
    module = _load_pack_module()
    source = tmp_path / "src"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        module.pack_weights(source, tmp_path / "out.tar.gz")
