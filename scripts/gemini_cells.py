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
  - Kaggle Models/Datasets: paste the full Kaggle URL (or handle) in `KAGGLE_REF`;
    create a Kaggle API token at https://www.kaggle.com/settings/api and add it
    in Colab Secrets as `KAGGLE_API_TOKEN` (or paste it at the hidden prompt).
    Model URLs with `/pytorch/default/<version>` are supported.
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
- `MODULES` defaults to `punct,rules` so SAGE is not downloaded; add `spelling`
  if you want SAGE too.
- If your deployed punct code lives in your own fork or branch, edit `REPO_URL`
  and `REPO_REF` in the install cell.

Run all cells top to bottom.""",
    ),
    (
        "code",
        """REPO_URL = "https://github.com/maxmine2/grammophone.git"  #@param {type:"string"}
REPO_REF = "v1.0"  #@param {type:"string"}
!pip install -q git+{REPO_URL}@{REPO_REF} kagglehub""",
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
KAGGLE_REF = ""  #@param {type:"string"}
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
MODULES = "punct,rules"  #@param {type:"string"}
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
from pathlib import Path
from grammophone.colab_helpers import run_cli

test_file = next(
    (
        p for p in (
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
