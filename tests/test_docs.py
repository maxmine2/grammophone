from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def test_generated_docs_are_up_to_date() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_docs.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + result.stdout


def test_notebook_is_up_to_date_and_valid() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_notebook.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    path = ROOT / "notebooks" / "grammophone_colab.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    assert len(notebook.cells) >= 6
    assert notebook.cells[0].cell_type == "markdown"
    text = "\n".join(cell.source for cell in notebook.cells)
    for needle in (
        'REPO_REF = "latest"',
        'REPO_URL = "https://github.com/maxmine2/grammophone.git"',
        '"/content/grammophone"',
        "OPENROUTER_API_KEY",
        "ROUTERAI_API_KEY",
        "GRAMMOPHONE_WEIGHTS_TOKEN",
        "KAGGLE_API_TOKEN",
        "KAGGLE_REF",
        "kagglehub",
        "configure_secrets",
        "PUNCT_WEIGHTS_DIR",
        "resolve_punct_weights",
        "GRAMMOPHONE_WEIGHTS_URL",
        "GRAMMOPHONE_WEIGHTS_SHA256",
        "grammophone",
        "doctor",
        "probe",
        '"warmup"',
        '"report"',
        "evaluate_markdown",
        "run_stats_markdown",
        "render_check_examples_markdown",
        "input.txt",
        "gold.m2",
    ):
        assert needle in text, needle
    assert "sk-" not in text


def _relative_links(markdown: str) -> list[str]:
    links = []
    for match in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", markdown):
        target = match.group(1).strip().split()[0].strip("<>")
        if not target or target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        links.append(target.split("#", 1)[0])
    return [link for link in links if link]


def test_all_relative_doc_links_resolve() -> None:
    files = [ROOT / "README.md", ROOT / "README.ru.md"]
    files.extend(sorted((ROOT / "docs").glob("*.md")))
    missing: list[str] = []
    checked = 0
    for path in files:
        assert path.is_file(), path
        text = path.read_text(encoding="utf-8")
        for link in _relative_links(text):
            checked += 1
            target = (path.parent / link).resolve()
            if not target.exists():
                missing.append(f"{path.relative_to(ROOT)} -> {link}")
    assert checked > 0
    assert missing == []


def test_no_secret_like_tokens_or_weights_urls_in_tracked_text() -> None:
    patterns = [re.compile(r"sk-[A-Za-z0-9]{12,}"), re.compile(r"ghp_[A-Za-z0-9]{12,}")]
    roots = [ROOT / "README.md", ROOT / "README.ru.md", ROOT / "docs", ROOT / "src", ROOT / "scripts"]
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        else:
            files.extend(p for p in root.rglob("*") if p.is_file() and p.suffix in {".py", ".md", ".json"})
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in patterns:
            assert not pattern.search(text), f"secret-like token in {path}"
        assert "weights-url\" default=\"" not in text
