#!/usr/bin/env python3
"""Generate notebooks/grammophone_colab.ipynb with nbformat."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "grammophone_colab.ipynb"
GEMINI_OUT = ROOT / "notebooks" / "gemini_decisions2_colab.ipynb"

CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        """# grammophone

**Where to put the files** (Files panel on the left, `/content`):

- `input.txt` (or any number of `.txt` files) — Russian text to correct
- `gold.m2` — optional reference for evaluation

**Where to put the keys** (Secrets panel on the left, key icon):

- `OPENROUTER_API_KEY`
- `ROUTERAI_API_KEY`
- `GRAMMOPHONE_WEIGHTS_URL`
- `GRAMMOPHONE_WEIGHTS_SHA256`

**How to start:** use a T4 GPU runtime, then run all cells top to bottom.""",
    ),
    (
        "code",
        """REPO_URL = "https://github.com/maxmine2/grammophone.git"
REPO_REF = "latest"

import re
import subprocess
import sys
from pathlib import Path


def resolve_ref(repo_url: str, ref: str) -> str:
    out = subprocess.run(
        ["git", "ls-remote", "--heads", "--tags", repo_url],
        capture_output=True, text=True, check=True,
    ).stdout
    names = [
        line.split("\\t", 1)[1]
        .removeprefix("refs/heads/")
        .removeprefix("refs/tags/")
        .removesuffix("^{}")
        for line in out.splitlines()
        if "\\t" in line
    ]
    if ref in names:
        return ref
    if ref.lower() == "latest":
        tags = [
            name for name in set(names)
            if re.fullmatch(r"[vV]?\\d+(?:\\.\\d+)*", name)
        ]
        if tags:
            chosen = max(
                tags,
                key=lambda name: tuple(
                    int(part) for part in name.lstrip("vV").split(".")
                ),
            )
            print(f"ref 'latest' -> {chosen!r}")
            return chosen
        if "main" in names:
            print("ref 'latest': no tags found; using 'main'")
            return "main"
    matches = [name for name in names if name.lower() == ref.lower()]
    if matches:
        print(f"ref {ref!r} not found; using {matches[0]!r}")
        return matches[0]
    raise RuntimeError(f"ref {ref!r} not found on {repo_url}; available: {sorted(set(names))}")


ref = resolve_ref(REPO_URL, REPO_REF)
repo = Path("/content/grammophone")
if (repo / ".git").is_dir():
    subprocess.run(["git", "-C", str(repo), "fetch", "--depth", "1", "origin", ref], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-f", "FETCH_HEAD"], check=True)
else:
    repo.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", "--branch", ref, REPO_URL, str(repo)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo)], check=True)
print("grammophone code:", repo, ref)
if str(repo / "src") not in sys.path:
    sys.path.insert(0, str(repo / "src"))""",
    ),
    (
        "code",
        """from grammophone.colab_helpers import configure_secrets

status = configure_secrets([
    "OPENROUTER_API_KEY",
    "ROUTERAI_API_KEY",
    "GRAMMOPHONE_WEIGHTS_URL",
    "GRAMMOPHONE_WEIGHTS_SHA256",
])
for name, state in status.items():
    print(f"{name}: {state}")""",
    ),
    (
        "code",
        """from pathlib import Path
from google.colab import files

TEXT_INPUTS = sorted(
    str(path) for path in Path(".").glob("*.txt")
    if path.name != "out.txt"
)
if not TEXT_INPUTS:
    uploaded = files.upload()
    for name, data in uploaded.items():
        Path(name).write_bytes(data)
    TEXT_INPUTS = sorted(
        name for name in uploaded if name.lower().endswith(".txt")
    )
if not TEXT_INPUTS:
    Path("input.txt").write_text("", encoding="utf-8")
    TEXT_INPUTS = [str(Path("input.txt"))]
OUTPUT_DIR = "outputs" if len(TEXT_INPUTS) > 1 else "."
for name in TEXT_INPUTS:
    print(name, Path(name).stat().st_size, "bytes")""",
    ),
    (
        "code",
        """from grammophone.colab_helpers import build_run_command, run_cli

run_cli(["grammophone", "warmup"])
if len(TEXT_INPUTS) > 1:
    command = build_run_command(TEXT_INPUTS, out_m2=OUTPUT_DIR)
else:
    command = build_run_command(TEXT_INPUTS[0])
code, run_out = run_cli(command)
print("exit code:", code)""",
    ),
    (
        "code",
        """from pathlib import Path
from IPython.display import HTML, Markdown, display
from grammophone.colab_helpers import eval_markdown, run_cli

multiple = len(TEXT_INPUTS) > 1
to_download = []
for input_path in TEXT_INPUTS:
    stem = Path(input_path).stem
    if multiple:
        out_m2 = f"{OUTPUT_DIR}/{stem}.m2"
        debug_json = f"debug.{stem}.json"
        report_html = f"{OUTPUT_DIR}/{stem}.report.html"
    else:
        out_m2 = "out.m2"
        debug_json = "debug.json"
        report_html = "report.html"
    run_cli([
        "grammophone", "report",
        "--debug-json", debug_json,
        "--input", input_path,
        "--out", report_html,
    ])
    display(HTML(filename=report_html))
    if Path("gold.m2").exists():
        display(Markdown(eval_markdown(out_m2, "gold.m2", debug_json)))
    for name in (out_m2, out_m2[:-3] + ".txt", report_html):
        if Path(name).exists() and name not in to_download:
            to_download.append(name)

from google.colab import files
for name in to_download:
    files.download(name)""",
    ),
]


from gemini_cells import GEMINI_CELLS  # noqa: E402


def _build(cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    nb = new_notebook()
    for idx, (kind, source) in enumerate(cells):
        cell = new_markdown_cell(source) if kind == "markdown" else new_code_cell(source)
        cell["id"] = f"cell-{idx:02d}"
        nb.cells.append(cell)
    nb.metadata.update(
        {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        }
    )
    return nb


def _render(nb: nbformat.NotebookNode) -> str:
    nbformat.validate(nb)
    return nbformat.writes(nb, version=4)


def build_notebook() -> nbformat.NotebookNode:
    return _build(CELLS)


def render_notebook() -> str:
    return _render(build_notebook())


def build_gemini_notebook() -> nbformat.NotebookNode:
    return _build(GEMINI_CELLS)


def render_gemini_notebook() -> str:
    return _render(build_gemini_notebook())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the Colab notebooks")
    parser.add_argument("--check", action="store_true", help="exit 1 if stale")
    args = parser.parse_args(argv)
    outputs = [
        (OUT, render_notebook()),
        (GEMINI_OUT, render_gemini_notebook()),
    ]
    if args.check:
        stale = [
            str(path)
            for path, rendered in outputs
            if not path.exists() or path.read_text(encoding="utf-8") != rendered
        ]
        if stale:
            print(
                f"{', '.join(stale)} stale; run scripts/make_notebook.py",
                file=sys.stderr,
            )
            return 1
        print("notebooks are up to date")
        return 0
    for path, rendered in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
