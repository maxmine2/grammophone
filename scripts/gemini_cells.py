"""Cell definitions for notebooks/gemini_decisions2_colab.ipynb."""

GEMINI_CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        """# grammophone: punct + Gemini Decisions 2 (Colab T4)

Use a **T4 GPU** runtime: `Runtime -> Change runtime type -> T4 GPU`.
Then run all cells top to bottom; there is nothing to edit.

- The install cell fetches the latest release from GitHub into
  `/content/grammophone` and installs it editable.
- Put your text in `/content/input.txt`. If it is missing or empty, a small
  sample text is used automatically.
- Add keys in Colab Secrets (key icon on the left):
  - `OPENROUTER_API_KEY` or `ROUTERAI_API_KEY` for `google/gemini-decision-2`
    (the default `auto` backend). The chat fallback uses
    `anthropic/claude-haiku-5.5` with the same key and base URL automatically.
  - `KAGGLE_API_TOKEN` for the default Kaggle weights model
    `maxbdk/grammophone_punct/pytorch/default`.
  - Optional: `GRAMMOPHONE_WEIGHTS_TOKEN`, `GRAMMOPHONE_WEIGHTS_URL`,
    `GRAMMOPHONE_WEIGHTS_SHA256`.
- Weights are found automatically from `/content/punct_weights`, Google Drive
  (`/content/drive/MyDrive/punct_weights`), or Kaggle (the default model).
- All modules (`spelling,punct,rules`) and all punctuation labels are enabled.
- Evaluation is shown inline as tables (F1, failed sentences, most common
  missed/spurious edits and quick fixes) instead of downloading files. Put a
  reference in `/content/gold.m2` (or Drive) to score your own `input.txt`;
  otherwise the all-data check below evaluates every example pair.""",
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
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", str(repo), "kagglehub", "pytest", "nbformat"],
    check=True,
)
print("grammophone code:", repo, ref)
if str(repo / "src") not in sys.path:
    sys.path.insert(0, str(repo / "src"))""",
    ),
    (
        "code",
        """from grammophone.colab_helpers import configure_secrets

LLM_BACKEND = "auto"

KEY_STATUS = configure_secrets([
    "OPENROUTER_API_KEY",
    "ROUTERAI_API_KEY",
    "GRAMMOPHONE_WEIGHTS_TOKEN",
    "KAGGLE_API_TOKEN",
])
for name, state in KEY_STATUS.items():
    print(f"{name}: {state}")""",
    ),
    (
        "code",
        """import os
import shutil
from pathlib import Path
from grammophone.colab_helpers import resolve_kaggle_weights, resolve_punct_weights

KAGGLE_REF = "maxbdk/grammophone_punct/pytorch/default"
PUNCT_WEIGHTS_DIR = "/content/punct_weights"
DRIVE_WEIGHTS_DIR = "/content/drive/MyDrive/punct_weights"


def _weights_ready(path: str) -> str:
    if not path:
        return ""
    candidate = Path(path).expanduser()
    if (
        candidate.is_dir()
        and (candidate / "config.json").is_file()
        and (candidate / "model.safetensors").is_file()
    ):
        return str(candidate)
    return ""


candidates = [
    PUNCT_WEIGHTS_DIR,
    os.environ.get("GRAMMOPHONE_WEIGHTS_DIR", ""),
    DRIVE_WEIGHTS_DIR,
    "/content/models/grammophone_punct-ver4",
    "/content/grammophone_punct-ver4",
]
weights_dir = next((found for c in candidates if (found := _weights_ready(c))), "")
if not weights_dir:
    try:
        weights_dir = resolve_kaggle_weights(
            KAGGLE_REF, "auto", target_dir=PUNCT_WEIGHTS_DIR
        ) or ""
    except Exception as exc:
        print("Kaggle weights unavailable:", exc)
        weights_dir = ""
RESOLVED_WEIGHTS = resolve_punct_weights(
    weights_dir, os.environ.get("GRAMMOPHONE_WEIGHTS_URL", "")
)
if RESOLVED_WEIGHTS is None:
    raise RuntimeError(
        "punct weights not found; set KAGGLE_API_TOKEN or GRAMMOPHONE_WEIGHTS_URL in Colab Secrets"
    )
if RESOLVED_WEIGHTS.startswith("/content/drive/") and RESOLVED_WEIGHTS != PUNCT_WEIGHTS_DIR:
    local_weights = Path(PUNCT_WEIGHTS_DIR)
    if not (local_weights / "model.safetensors").is_file():
        print("copying punct weights from Drive to local disk...")
        shutil.copytree(RESOLVED_WEIGHTS, local_weights, dirs_exist_ok=True)
    RESOLVED_WEIGHTS = str(local_weights)
os.environ["GRAMMOPHONE_WEIGHTS_DIR"] = RESOLVED_WEIGHTS
print("punct weights:", RESOLVED_WEIGHTS)""",
    ),
    (
        "code",
        """from pathlib import Path

SAMPLE_TEXT = (
    "Он тоже пришёл домой.\\n"
    "Он сказал что придёт завтра.\\n"
)
INPUT_PATH = Path("/content/input.txt")
DRIVE_INPUT = Path("/content/drive/MyDrive/input.txt")
if (not INPUT_PATH.exists() or not INPUT_PATH.read_text(encoding="utf-8").strip()) and DRIVE_INPUT.is_file():
    INPUT_PATH = DRIVE_INPUT
if not INPUT_PATH.exists() or not INPUT_PATH.read_text(encoding="utf-8").strip():
    INPUT_PATH.write_text(SAMPLE_TEXT, encoding="utf-8")
print(INPUT_PATH.resolve(), INPUT_PATH.stat().st_size, "bytes")""",
    ),
    (
        "code",
        """from IPython.display import Markdown, display
from grammophone.colab_helpers import doctor_table, run_cli

code, doctor_out = run_cli([
    "grammophone", "doctor",
    "--device", "cuda",
    "--llm-backend", LLM_BACKEND,
    "--weights-dir", RESOLVED_WEIGHTS,
])
display(Markdown(doctor_table(doctor_out)))
code, probe_out = run_cli([
    "grammophone", "probe",
    "--llm-backend", LLM_BACKEND,
])
print("probe exit code:", code)""",
    ),
    (
        "code",
        """from grammophone.colab_helpers import build_run_command, run_cli

command = build_run_command(
    str(INPUT_PATH),
    out_m2="out.m2",
    debug_json="debug.json",
    llm_backend=LLM_BACKEND,
    budget_usd=0.05,
    weights_dir=RESOLVED_WEIGHTS,
    device="cuda",
)
code, run_out = run_cli(command)
print("exit code:", code)""",
    ),
    (
        "code",
        """from pathlib import Path
from IPython.display import HTML, display
from grammophone.colab_helpers import run_cli

run_cli([
    "grammophone", "report",
    "--debug-json", "debug.json",
    "--input", str(INPUT_PATH),
    "--out", "report.html",
])
display(HTML(filename="report.html"))""",
    ),
    (
        "code",
        """import importlib
import subprocess
import sys
from pathlib import Path
from IPython.display import Markdown, display

REPO_DIR = Path("/content/grammophone")
REPO_SRC = REPO_DIR / "src"
if not (REPO_SRC / "grammophone" / "analysis.py").is_file():
    if not (REPO_DIR / ".git").is_dir():
        subprocess.run(
            [
                "git", "clone", "--depth", "1", "--branch", "latest",
                "https://github.com/maxmine2/grammophone.git", str(REPO_DIR),
            ],
            check=True,
        )
    else:
        subprocess.run(
            ["git", "-C", str(REPO_DIR), "fetch", "--depth", "1", "origin", "latest"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(REPO_DIR), "checkout", "-f", "FETCH_HEAD"],
            check=True,
        )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO_DIR)],
        check=True,
    )
if str(REPO_SRC) in sys.path:
    sys.path.remove(str(REPO_SRC))
sys.path.insert(0, str(REPO_SRC))
for name in list(sys.modules):
    if name == "grammophone" or name.startswith("grammophone."):
        del sys.modules[name]
importlib.invalidate_caches()
import grammophone.analysis as analysis
print("analysis module:", analysis.__file__)

gold_candidates = [
    Path("/content/gold.m2"),
    Path("/content/drive/MyDrive/gold.m2"),
    INPUT_PATH.with_suffix(".gold.m2"),
]
GOLD_PATH = next((p for p in gold_candidates if p.is_file()), None)
if GOLD_PATH is not None:
    display(Markdown(analysis.evaluate_markdown("out.m2", str(GOLD_PATH), "debug.json")))
else:
    display(Markdown(analysis.run_stats_markdown("debug.json")))""",
    ),
    (
        "code",
        """import importlib
import json
import sys
from pathlib import Path
from IPython.display import Markdown, display
from grammophone.colab_helpers import run_cli

REPO_DIR = Path("/content/grammophone")
REPO_SRC = REPO_DIR / "src"
if str(REPO_SRC) in sys.path:
    sys.path.remove(str(REPO_SRC))
sys.path.insert(0, str(REPO_SRC))
for name in list(sys.modules):
    if name == "grammophone" or name.startswith("grammophone."):
        del sys.modules[name]
importlib.invalidate_caches()
import grammophone.analysis as analysis

RUN_ALL_DATA_CHECK = True
EVAL_JSON = Path("/content/eval_summary.json")
if RUN_ALL_DATA_CHECK:
    code, eval_out = run_cli([
        sys.executable,
        str(repo / "scripts" / "check_examples.py"),
        "--device", "cuda",
        "--llm-backend", LLM_BACKEND,
        "--budget-usd", "0.05",
        "--weights-dir", RESOLVED_WEIGHTS,
        "--json-out", str(EVAL_JSON),
    ])
    print("check_examples exit code:", code)
    if EVAL_JSON.is_file():
        payload = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
        display(Markdown(analysis.render_check_examples_markdown(payload)))
else:
    print("all-data check skipped; set RUN_ALL_DATA_CHECK = True to run")""",
    ),
    (
        "code",
        """import sys
from pathlib import Path
from grammophone.colab_helpers import run_cli

test_file = next(
    (
        p for p in (
            Path("/content/grammophone/tests/test_gemini_decisions2.py"),
            Path("tests/test_gemini_decisions2.py"),
            Path("test_gemini_decisions2.py"),
        )
        if p.is_file()
    ),
    None,
)
if test_file is None:
    print("test file not found; clone the repo or upload tests/test_gemini_decisions2.py")
else:
    code, _ = run_cli([sys.executable, "-m", "pytest", "-q", str(test_file), "-s"])
    print("test exit code:", code)""",
    ),
]
