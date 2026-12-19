from __future__ import annotations

import hashlib
import io
import json
import logging
import tarfile
from pathlib import Path

import pytest

from grammophone import weights


def _make_weights_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"fake")
    (path / "labels.json").write_text('["O", ","]', encoding="utf-8")
    (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return path


def _make_archive_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class _FakeResponse:
    def __init__(self, data: bytes, content_length: bool = False) -> None:
        self.data = data
        self.headers = {"content-length": str(len(data))} if content_length else {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 8192):
        for start in range(0, len(self.data), chunk_size):
            yield self.data[start:start + chunk_size]


def test_explicit_weights_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_URL", raising=False)
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_DIR", raising=False)
    source = _make_weights_dir(tmp_path / "weights")
    assert weights.ensure_weights(weights_dir=source) == source


def test_env_weights_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = _make_weights_dir(tmp_path / "weights")
    monkeypatch.setenv("GRAMMOPHONE_WEIGHTS_DIR", str(source))
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_URL", raising=False)
    assert weights.ensure_weights() == source


def test_complete_cache_is_used_without_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_URL", raising=False)
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_SHA256", raising=False)
    cache = _make_weights_dir(tmp_path / "punct-v1")
    (cache / weights.MARKER_NAME).write_text("abc123\n", encoding="utf-8")
    assert weights.ensure_weights(cache_dir=cache) == cache


def test_missing_weights_logs_one_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog
) -> None:
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_URL", raising=False)
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_SHA256", raising=False)
    with caplog.at_level(logging.ERROR):
        result = weights.ensure_weights(cache_dir=tmp_path / "missing")
    assert result is None
    messages = [r.message for r in caplog.records if r.message == weights.DISABLED_MSG]
    assert messages == [weights.DISABLED_MSG]


def test_url_download_extract_and_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive = _make_archive_bytes(
        {
            "config.json": b"{}",
            "model.safetensors": b"weights",
            "labels.json": b'["O", ","]',
            "tokenizer_config.json": b"{}",
        }
    )
    sha = hashlib.sha256(archive).hexdigest()
    calls: list[str] = []

    def fake_get(url: str, **kwargs):
        calls.append(url)
        return _FakeResponse(archive)

    monkeypatch.setattr(weights.requests, "get", fake_get)
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_SHA256", raising=False)
    cache = tmp_path / "punct-v1"
    found = weights.ensure_weights(
        weights_url="https://example.test/punct.tar.gz",
        cache_dir=cache,
        sha256=sha,
        retries=2,
        retry_delay=0,
    )
    assert found == cache
    assert calls == ["https://example.test/punct.tar.gz"]
    assert (cache / "model.safetensors").read_bytes() == b"weights"
    assert (cache / weights.MARKER_NAME).read_text(encoding="utf-8").strip() == sha


def test_url_sha_mismatch_fails_after_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog
) -> None:
    archive = _make_archive_bytes(
        {
            "config.json": b"{}",
            "model.safetensors": b"weights",
            "labels.json": b'["O"]',
        }
    )
    calls: list[str] = []

    def fake_get(url: str, **kwargs):
        calls.append(url)
        return _FakeResponse(archive)

    monkeypatch.setattr(weights.requests, "get", fake_get)
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_DIR", raising=False)
    cache = tmp_path / "punct-v1"
    with caplog.at_level(logging.ERROR):
        found = weights.ensure_weights(
            weights_url="https://example.test/punct.tar.gz",
            cache_dir=cache,
            sha256="0" * 64,
            retries=2,
            retry_delay=0,
        )
    assert found is None
    assert len(calls) == 2
    assert not cache.exists()


def test_unsafe_archive_member_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive = _make_archive_bytes(
        {
            "config.json": b"{}",
            "model.safetensors": b"w",
            "labels.json": b'["O"]',
            "../escape.txt": b"bad",
        }
    )
    monkeypatch.setattr(
        weights.requests, "get", lambda url, **kwargs: _FakeResponse(archive)
    )
    monkeypatch.delenv("GRAMMOPHONE_WEIGHTS_DIR", raising=False)
    cache = tmp_path / "punct-v1"
    assert (
        weights.ensure_weights(
            weights_url="https://example.test/w.tar.gz",
            cache_dir=cache,
            retries=1,
            retry_delay=0,
        )
        is None
    )
    assert not (tmp_path / "escape.txt").exists()
