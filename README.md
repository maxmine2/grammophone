# grammophone

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maxmine2/grammophone/blob/latest/notebooks/grammophone_colab.ipynb)

Russian GEC tool for spelling, punctuation and grammar correction. It outputs standard M2
edit files, corrected plain text, and an HTML diff report. Every stage fails soft: missing
weights, models or LLM keys are logged and skipped, and the run still produces valid M2.

## Install

Target runtime: Google Colab T4 (16 GB VRAM), Python 3.10+, internet available.

```bash
pip install git+https://github.com/maxmine2/grammophone.git@v1.0
```

### 3-command quickstart

```bash
grammophone warmup
grammophone doctor
grammophone examples/sample.txt -o out.m2 --format both --llm-backend none
```

`--format both` writes M2 to `out.m2` and detokenized corrected text to `out.txt`.
Add `--debug-json debug.json` and then:

```bash
grammophone report --debug-json debug.json --input examples/sample.txt --out report.html
```

### Update code in Colab (no uploads)

The notebooks clone/pull this repo into `/content/grammophone` and install it editable, so
code, tests and examples come straight from GitHub. `REPO_REF` defaults to `latest`, which
resolves to the rolling `latest` tag updated by `ship.py` (or the newest version tag, or
`main` if there are no tags; set `REPO_REF = "main"` for unreleased commits). The update
loop is:

1. Edit locally (notebooks are generated from `scripts/gemini_cells.py` and
   `scripts/make_notebook.py`; `ship.py` regenerates them automatically).
2. Run one command to commit, push, and print the Colab links:

```bash
python scripts/ship.py -m "what changed"
```

3. Open the printed notebook link (or re-run the first cell in an already-open Colab tab).

Nothing needs to be uploaded to Colab except your input text, keys and weights.

### Local development

```bash
python -m venv .venv
pip install -e .
pytest -q
```

See the Colab notebooks: [notebooks/grammophone_colab.ipynb](notebooks/grammophone_colab.ipynb) and
[notebooks/gemini_decisions2_colab.ipynb](notebooks/gemini_decisions2_colab.ipynb).
Russian README: [README.ru.md](README.ru.md).

## CLI

```text
grammophone INPUT.txt [INPUT2.txt ...] -o OUT.m2|OUT_DIR [options]
grammophone warmup   [--weights-dir D] [--weights-url U] [--device auto|cuda|cpu]
grammophone doctor   [--weights-dir D] [--weights-url U] [--llm-backend ...]
grammophone probe    [--llm-backend auto|openrouter|routerai|chat|none]
grammophone eval     --pred P.m2 --gold G.m2 [--debug-json F]
grammophone report   --debug-json D.json --input IN.txt --out report.html
```

Passing several input files runs them in one process and keeps SAGE, punct and Stanza
models loaded between files instead of releasing/reloading them. With multiple inputs,
`-o` is an output directory: each file writes `<OUT_DIR>/<input-stem>.m2` (or `.txt` for
`--format text` and `both`). `--debug-json F.json` becomes `F.<input-stem>.json`, while
a directory (or extensionless path) receives `<input-stem>.json`. The LLM budget is
shared across the whole batch.

```bash
grammophone a.txt b.txt c.txt -o out_dir --format both --debug-json debug.json
```

Main options:

| Option | Description |
| --- | --- |
| `-o OUT` | Output path (M2 by default); output directory with multiple inputs |
| `--format m2\|text\|both` | M2, detokenized text, or both (`OUT.txt` sibling) |
| `--device auto\|cuda\|cpu` | Device selection |
| `--llm-backend auto\|openrouter\|routerai\|chat\|none` | LLM arbitration mode; `none` is local-only |
| `--budget-usd 0.05` | Hard USD estimate cap for LLM calls |
| `--modules spelling,punct,rules` | Enabled modules |
| `--disable slug,...` | Disable specific slugs/sources before merge |
| `--punct-labels` | Enabled punctuation labels (default all except en dash `–` and hyphen `-`) |
| `--t-ins / --t-del / --t-rep` | Punctuation thresholds (default 0.60 / 0.85 / 0.85) |
| `--weights-dir D` / `--weights-url U` | Punct weights directory or `.tar.gz` URL |
| `--debug-json F` | Per-candidate debug JSON with statuses and reasons |
| `--group-sentences N` | Group consecutive sentences per LLM request |
| `--noop-style line\|none` | Emit or omit M2 noop lines |

## Outputs

- `out.m2`: token-level M2 edits. `S ` line has original tokens; `A start end|||type|||repl|||REQUIRED|||-NONE-|||0`; noop lines use `A -1 -1|||noop|||...`.
- `out.txt`: corrected, detokenized text (`--format text|both`).
- `debug.json`: final edits plus every candidate with `source`, `slug`, `conf`, `status`, `reason`, and `llm_cost_usd`.
- `report.html`: colored before/after diff per sentence, counts per slug/source, LLM cost line, rejected/arbitrated candidates.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `OPENROUTER_API_KEY` | Enables OpenRouter decisions backend (primary) |
| `ROUTERAI_API_KEY` | Enables RouterAI decisions backend (fallback) |
| `GRAMMOPHONE_ROUTERAI_BASE_URL` | RouterAI base URL (default `https://routerai.ru/api/v1`) |
| `GRAMMOPHONE_ROUTERAI_DECISIONS_MODEL` | RouterAI decisions model slug (verify in catalog) |
| `GRAMMOPHONE_CHAT_MODEL` | Chat model (default `anthropic/claude-haiku-5.5`); reuses decisions key/base URL by default |
| `GRAMMOPHONE_CHAT_BASE_URL` | Chat base URL (default `https://api.openai.com/v1`) |
| `GRAMMOPHONE_CHAT_API_KEY` / `OPENAI_API_KEY` | Chat backend key |
| `GRAMMOPHONE_PRICE_IN_<NAME>` / `GRAMMOPHONE_PRICE_OUT_<NAME>` | USD per 1M tokens override (e.g. `OPENROUTER`) |
| `GRAMMOPHONE_WEIGHTS_DIR` | Extracted punct weights directory |
| `GRAMMOPHONE_WEIGHTS_URL` | Punct weights archive URL (set by you; never hardcoded) |
| `GRAMMOPHONE_WEIGHTS_SHA256` | Expected archive sha256 |
| `GRAMMOPHONE_SAGE_MODEL` | SAGE Hugging Face repo override |
| `GRAMMOPHONE_SAGE_TOKENIZER` | SAGE tokenizer repo override |
| `GRAMMOPHONE_HF_CACHE` | Explicit Hugging Face cache directory |

Note: `GRAMMOPHONE_LLM_BACKEND` is mentioned in the original spec but is not read by the
current CLI; use `--llm-backend`. Default pricing is $0.10 per 1M input tokens, $0 output;
the budget cap is applied to the USD estimate and requests that would exceed it are skipped.

## Models and weights

### Spelling: SAGE v1.1.0

Default model is `ai-forever/sage-v1.1.0` with tokenizer `ai-forever/FRED-T5-1.7B`; it
uses `T5ForConditionalGeneration`, the `<LM>` prefix, and `use_cache=True`. It loads lazily
and is downloaded automatically by Hugging Face when missing; `grammophone warmup`
pre-downloads only `model.safetensors`, config files and tokenizer files (not the duplicate
`pytorch_model.bin`). See [HANDOFF.md](HANDOFF.md) for the live observed format.

### Punctuation weights: how obtained (no URL here)

Weights are not bundled or hardcoded. Resolution order:

1. `--weights-dir` or `GRAMMOPHONE_WEIGHTS_DIR` (extracted directory).
2. `~/.cache/grammophone/punct-v1/` if complete (`.complete` marker with sha256).
3. `--weights-url` or `GRAMMOPHONE_WEIGHTS_URL` (a `.tar.gz` you host), with optional
   `GRAMMOPHONE_WEIGHTS_SHA256` verification, extracted into the cache.
4. Otherwise punct is disabled with one clear log message and the run continues.

Build an archive and print its sha256:

```bash
python scripts/pack_weights.py path/to/weights_dir -o punct-v1.tar.gz
```

The archive layout is `config.json`, `model.safetensors` (fp16), tokenizer files, and
`labels.json`. The target weights archive is ~808 MiB (per the task brief; not verified in
this repo). Details: [docs/WEIGHTS.md](docs/WEIGHTS.md).

The XLM-RoBERTa preprocessing in `grammophone/modules/punct_model.py:_build_model_inputs`
matches the training protocol: fast tokenizer with `is_split_into_words=True`, labels read
from the first subtoken of each word token, and full punctuation context via `predict_tokens`.

### Stanza

Stanza Russian (`tokenize,pos,lemma,depparse`) is downloaded at first use and by
`grammophone warmup`. Runtime verification checks sentence/word counts and logs the feature
keys found. Rules needing Stanza are skipped when it is unavailable.

## Limitations

- M3 punctuation inference is partial: the training-time preprocessing snippet is missing
  (see [HANDOFF.md](HANDOFF.md)); real weights disable punct with a clear logged error.
- Live Stanza and live LLM response schemas/STATE_KEY were not observed in this environment;
  they are marked unverified in [docs/LLM_BACKENDS.md](docs/LLM_BACKENDS.md) and HANDOFF.
- Long-sentence (>60 word) windowing is not implemented yet.
- Fresh Colab `pip install git+...` installs the package only; `examples/` is in the repo,
  not the wheel. The Colab notebook asks you to upload `input.txt` (or place it in `/content`).
- Synthetic evaluation results are not the same as results on real text.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/ERROR_TAXONOMY.md](docs/ERROR_TAXONOMY.md) (generated)
- [docs/ORTHOGRAPHY_RULES.md](docs/ORTHOGRAPHY_RULES.md) (A–K rule catalog)
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) (generated)
- [docs/EVALUATION.md](docs/EVALUATION.md) (generated results)
- [docs/LLM_BACKENDS.md](docs/LLM_BACKENDS.md)
- [docs/WEIGHTS.md](docs/WEIGHTS.md)
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)
- [docs/CHANGELOG.md](docs/CHANGELOG.md)
- [HANDOFF.md](HANDOFF.md)

## Synthetic evaluation

```bash
python scripts/make_synthetic_gold.py --count 500 --seed 42
grammophone eval --pred out.m2 --gold examples/synthetic.gold.m2 --debug-json debug.json
```

`grammophone eval` prints P/R/F1/F0.5 overall, per type (slug), and per source.
Matching ignores type and noop lines.
