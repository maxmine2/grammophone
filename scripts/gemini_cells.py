"""Cell definitions for notebooks/gemini_decisions2_colab.ipynb."""

GEMINI_CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        """# grammophone: punct + Gemini Decisions 2 (Colab T4)

Use a **T4 GPU** runtime: `Runtime -> Change runtime type -> T4 GPU`.

- Your punctuation model is already deployed. Set `PUNCT_WEIGHTS_DIR` to its
  extracted directory (default `/content/punct_weights`; also checked:
  `/content/models/grammophone_punct-ver4`) or paste an archive URL in
  `PUNCT_WEIGHTS_URL`. The directory needs `config.json`, `model.safetensors`,
  `labels.json` and tokenizer files.
- For private sharing, use either:
  - Kaggle Models/Datasets: `KAGGLE_REF` defaults to
    `maxbdk/grammophone_punct/pytorch/default`; replace it with your own full
    Kaggle URL (or handle) to use a different model. Create a Kaggle API token
    at https://www.kaggle.com/settings/api and add it in Colab Secrets as
    `KAGGLE_API_TOKEN` (or paste it at the hidden prompt). Model URLs with
    `/pytorch/default/<version>` are supported. Clear `KAGGLE_REF` to use a
    local directory or `PUNCT_WEIGHTS_URL` instead.
  - Google Drive: upload the weights folder to Drive, set `USE_GOOGLE_DRIVE = True`,
    and share the folder with your supervisor's account (viewer; not public).
  - Private Hugging Face repo: upload `punct-v1.tar.gz`, add your supervisor as a
    collaborator, put the `resolve/main/...` URL in `PUNCT_WEIGHTS_URL`, and set
    `GRAMMOPHONE_WEIGHTS_TOKEN` (or `HF_TOKEN`) in Colab Secrets or the prompt.
  - A private S3/R2/B2 bucket with a time-limited presigned GET URL also works in
    `PUNCT_WEIGHTS_URL`.
- Insert your key in the hidden prompt (or add it in Colab Secrets). Either
  `OPENROUTER_API_KEY` or `ROUTERAI_API_KEY` enables the decisions backend for
  `google/gemini-decision-2`.
- `MODULES` defaults to all modules (`spelling,punct,rules`); remove
  `spelling` if you do not want SAGE downloaded.
- If your deployed punct code lives in your own fork or branch, edit `REPO_URL`
  and `REPO_REF` in the install cell.
- The install cell clones/updates the repo at `/content/grammophone` from
  `REPO_REF` (default `latest`, the newest tag or rolling `latest` tag; set
  `main` for unreleased commits) and installs it editable, so code, tests and
  examples are all present. After pushing a new commit locally, re-run the
  install cell (no notebook or file uploads needed).

Run all cells top to bottom.""",
    ),
    (
        "code",
        """REPO_URL = "https://github.com/maxmine2/grammophone.git"  #@param {type:"string"}
REPO_REF = "latest"  #@param {type:"string"}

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
print("grammophone code:", repo, ref)""",
    ),
    (
        "code",
        """from grammophone.colab_helpers import configure_secrets

LLM_BACKEND = "auto"  #@param ["auto", "openrouter", "routerai"]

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
        """USE_GOOGLE_DRIVE = False  #@param {type:"boolean"}
DRIVE_WEIGHTS_DIR = "/content/drive/MyDrive/punct_weights"  #@param {type:"string"}

if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")""",
    ),
    (
        "code",
        """import os
import shutil
from pathlib import Path
from grammophone.colab_helpers import resolve_kaggle_weights, resolve_punct_weights

PUNCT_WEIGHTS_DIR = "/content/punct_weights"  #@param {type:"string"}
PUNCT_WEIGHTS_URL = ""  #@param {type:"string"}
KAGGLE_REF = "maxbdk/grammophone_punct/pytorch/default"  #@param {type:"string"}
KAGGLE_KIND = "auto"  #@param ["auto", "model", "dataset"]

weights_dir = ""
if KAGGLE_REF.strip():
    weights_dir = resolve_kaggle_weights(
        KAGGLE_REF, KAGGLE_KIND, target_dir="/content/punct_weights"
    ) or ""
else:
    candidates = [
        PUNCT_WEIGHTS_DIR,
        DRIVE_WEIGHTS_DIR if USE_GOOGLE_DRIVE else "",
        os.environ.get("GRAMMOPHONE_WEIGHTS_DIR", ""),
        "/content/models/grammophone_punct-ver4",
        "/content/grammophone_punct-ver4",
    ]
    weights_dir = next(
        (str(Path(c).expanduser()) for c in candidates if c and Path(c).expanduser().is_dir()),
        "",
    )
if weights_dir:
    missing = [
        name for name in ("config.json", "model.safetensors", "labels.json")
        if not (Path(weights_dir) / name).is_file()
    ]
    if missing:
        print("warning: missing files in weights dir:", missing)
RESOLVED_WEIGHTS = resolve_punct_weights(weights_dir, PUNCT_WEIGHTS_URL)
if RESOLVED_WEIGHTS is None:
    raise RuntimeError(
        "punct weights not found; set KAGGLE_REF, PUNCT_WEIGHTS_DIR or PUNCT_WEIGHTS_URL"
    )
if RESOLVED_WEIGHTS.startswith("/content/drive/") and RESOLVED_WEIGHTS != "/content/punct_weights":
    local_weights = Path("/content/punct_weights")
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
INPUT_PATH = Path("input.txt")  #@param {type:"string"}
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

BUDGET_USD = 0.05  #@param {type:"number"}
MODULES = "spelling,punct,rules"  #@param {type:"string"}
PUNCT_LABELS = ",,.,!,?,…,—,:,;"  #@param {type:"string"}

command = build_run_command(
    str(INPUT_PATH),
    out_m2="out.m2",
    debug_json="debug.json",
    llm_backend=LLM_BACKEND,
    budget_usd=BUDGET_USD,
    modules=MODULES,
    weights_dir=RESOLVED_WEIGHTS,
    punct_labels=PUNCT_LABELS,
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
display(HTML(filename="report.html"))
if Path("out.txt").exists():
    print(Path("out.txt").read_text(encoding="utf-8"))
try:
    from google.colab import files
    for name in ("out.m2", "out.txt", "debug.json", "report.html"):
        if Path(name).exists():
            files.download(name)
except Exception as exc:
    print("download skipped:", exc)""",
    ),
    (
        "code",
        """import sys
from grammophone.colab_helpers import run_cli

EVAL_BENCHMARK_ONLY = False  #@param {type:"boolean"}
EVAL_LIMIT = 0  #@param {type:"number"}
EVAL_SHOW_FAILING = 3  #@param {type:"number"}
EVAL_MODULES = MODULES  #@param {type:"string"}

eval_args = [
    sys.executable,
    str(repo / "scripts" / "check_examples.py"),
    "--device", "cuda",
    "--llm-backend", LLM_BACKEND,
    "--budget-usd", str(BUDGET_USD),
    "--modules", EVAL_MODULES,
    "--weights-dir", RESOLVED_WEIGHTS,
    "--show-failing", str(int(EVAL_SHOW_FAILING)),
]
if EVAL_BENCHMARK_ONLY:
    eval_args.append("--benchmark")
if int(EVAL_LIMIT) > 0:
    eval_args.extend(["--limit", str(int(EVAL_LIMIT))])
code, eval_out = run_cli(eval_args)
print("check_examples exit code:", code)""",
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
