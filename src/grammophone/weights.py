"""Punctuation weights resolution, download and cache helpers."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import time
from pathlib import Path

import requests

from grammophone.logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "grammophone" / "punct-v1"
MARKER_NAME = ".complete"
REQUIRED_FILES = ("config.json", "model.safetensors", "labels.json")
DISABLED_MSG = "punct module disabled: set GRAMMOPHONE_WEIGHTS_URL or --weights-dir"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_required_files(directory: Path) -> bool:
    return directory.is_dir() and all(
        (directory / name).is_file() for name in REQUIRED_FILES
    )


def read_marker(cache_dir: Path) -> str | None:
    marker = cache_dir / MARKER_NAME
    if not marker.is_file():
        return None
    try:
        return marker.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _is_complete_cache(cache_dir: Path, expected_sha: str | None) -> bool:
    if not _has_required_files(cache_dir):
        return False
    marker = read_marker(cache_dir)
    if not marker:
        return False
    if expected_sha and marker.lower() != expected_sha.lower():
        return False
    return True


def _is_safe_member(name: str) -> bool:
    if not name or name.startswith("/") or name.startswith("\\"):
        return False
    pure = Path(name)
    if pure.is_absolute():
        return False
    return ".." not in pure.parts


def _extract_archive(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if not _is_safe_member(member.name):
                raise ValueError(f"unsafe archive member: {member.name!r}")
            target = destination / member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                continue
            with open(target, "wb") as out:
                shutil.copyfileobj(source, out)


def _download_archive(
    url: str,
    destination: Path,
    expected_sha: str | None,
    retries: int,
    retry_delay: float,
    token: str | None = None,
) -> str:
    headers = {"Authorization": f"Bearer {token}"} if token else None
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(
                url, headers=headers, stream=True, timeout=(30, 120)
            ) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0) or 0)
                chunks = response.iter_content(chunk_size=1024 * 1024)
                if total > 0:
                    try:
                        from tqdm import tqdm

                        chunks = tqdm(
                            chunks,
                            total=total,
                            unit="B",
                            unit_scale=True,
                            desc="punct-weights",
                        )
                    except Exception:  # noqa: BLE001
                        pass
                digest = hashlib.sha256()
                with open(destination, "wb") as handle:
                    for chunk in chunks:
                        if not chunk:
                            continue
                        handle.write(chunk)
                        digest.update(chunk)
            actual = digest.hexdigest()
            if expected_sha and actual.lower() != expected_sha.lower():
                raise ValueError(
                    f"sha256 mismatch: expected {expected_sha}, got {actual}"
                )
            return actual
        except Exception as exc:  # noqa: BLE001 - retried below
            last_error = exc
            if destination.exists():
                destination.unlink()
            logger.debug(
                "weights download attempt %s/%s failed: %s",
                attempt,
                retries,
                exc,
            )
            if attempt < retries and retry_delay > 0:
                time.sleep(retry_delay)
    raise RuntimeError(f"weights download failed after {retries} attempts: {last_error}")


def ensure_weights(
    weights_dir: str | Path | None = None,
    weights_url: str | None = None,
    cache_dir: str | Path | None = None,
    sha256: str | None = None,
    retries: int = 3,
    retry_delay: float = 1.0,
    token: str | None = None,
) -> Path | None:
    """Resolve the punct weights directory, downloading it if configured."""

    explicit_dir = weights_dir or os.environ.get("GRAMMOPHONE_WEIGHTS_DIR")
    if explicit_dir:
        path = Path(explicit_dir).expanduser()
        if _has_required_files(path):
            return path
        logger.warning("weights dir is incomplete, ignoring: %s", path)

    cache = Path(cache_dir).expanduser() if cache_dir else DEFAULT_CACHE_DIR
    expected_sha = sha256 or os.environ.get("GRAMMOPHONE_WEIGHTS_SHA256")
    if _is_complete_cache(cache, expected_sha):
        return cache

    url = weights_url or os.environ.get("GRAMMOPHONE_WEIGHTS_URL")
    if not url:
        logger.error(DISABLED_MSG)
        return None

    auth_token = (
        token
        or os.environ.get("GRAMMOPHONE_WEIGHTS_TOKEN")
        or os.environ.get("HF_TOKEN")
        or None
    )
    archive = cache.with_name(cache.name + ".tar.gz.part")
    temp_dir = cache.with_name(cache.name + ".tmp")
    try:
        actual_sha = _download_archive(
            url, archive, expected_sha, retries, retry_delay, auth_token
        )
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        _extract_archive(archive, temp_dir)
        if not _has_required_files(temp_dir):
            raise ValueError(
                "archive is missing required files: " + ", ".join(REQUIRED_FILES)
            )
        if cache.exists():
            shutil.rmtree(cache)
        temp_dir.replace(cache)
        (cache / MARKER_NAME).write_text(actual_sha + "\n", encoding="utf-8")
        return cache
    except Exception as exc:  # noqa: BLE001 - fail soft
        logger.error("punct weights unavailable (%s); punct disabled", exc)
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        return None
    finally:
        if archive.exists():
            try:
                archive.unlink()
            except OSError:
                pass
