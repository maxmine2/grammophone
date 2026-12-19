# grammophone

Russian GEC tool for spelling, punctuation and grammar correction. It outputs
standard M2 edit files and optionally corrected plain text. Every stage fails
soft: missing weights, models or LLM keys are logged and skipped, and the run
still produces valid M2.

## Install

Target runtime: Google Colab T4 (16 GB VRAM), Python 3.10+, internet available.

### Colab / pip from GitHub

```python
!pip install -q git+https://github.com/maxmine2/grammophone.git@v1.0

# Downloads SAGE v1.1.0, Stanza Russian models, and punct weights (if configured)
!grammophone warmup

# Check versions, GPU/VRAM, weights, Stanza, and LLM reachability
!grammophone doctor

# Run on the sample file, writing M2 and corrected text
!grammophone examples/sample.txt -o out.m2 --format both --llm-backend auto

!grammophone eval --pred out.m2 --gold examples/sample.gold.m2
```

### Local development

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -e .
pytest -q
```

## CLI

```text
grammophone INPUT.txt -o OUT.m2 [options]
grammophone warmup   [--weights-dir D] [--weights-url U] [--device auto|cuda|cpu]
grammophone doctor   [--weights-dir D] [--weights-url U] [--llm-backend ...]
grammophone probe    [--llm-backend auto|openrouter|routerai|chat|none]
grammophone eval --pred P.m2 --gold G.m2 [--debug-json F]
```

Main options:

| Option | Description |
| --- | --- |
| `-o OUT` | Output path (M2 by default) |
| `--format m2\|text\|both` | M2, detokenized text, or both (`OUT.txt` sibling) |
| `--device auto\|cuda\|cpu` | Device selection |
| `--llm-backend auto\|openrouter\|routerai\|chat\|none` | LLM arbitration mode; `none` is local-only |
| `--budget-usd 0.05` | Hard USD estimate cap for LLM calls |
| `--modules spelling,punct,rules` | Enabled modules |
| `--disable slug,...` | Disable specific slugs/sources before merge |
| `--punct-labels ","` | Enabled punctuation labels (default comma only) |
| `--t-ins / --t-del / --t-rep` | Punctuation thresholds (default 0.60 / 0.85 / 0.85) |
| `--weights-dir D` / `--weights-url U` | Punct weights directory or `.tar.gz` URL |
| `--debug-json F` | Per-candidate debug JSON with statuses and reasons |
| `--group-sentences N` | Group consecutive sentences per LLM request |
| `--noop-style line\|none` | Emit or omit M2 noop lines |

### Seeing changed text

```bash
grammophone examples/sample.txt -o out.m2 --format both --llm-backend none
cat out.m2     # token-level edits: A start end|||type|||repl|||REQUIRED|||-NONE-|||0
cat out.txt    # corrected, detokenized text
```

`--debug-json debug.json` lists every candidate edit with `source`, `slug`,
`conf`, `status` and `reason`.

## Models and weights

### Spelling: SAGE v1.1.0

Default model is `ai-forever/sage-v1.1.0` with tokenizer
`ai-forever/FRED-T5-1.7B`; it uses `T5ForConditionalGeneration`, the `<LM>`
prefix, and `use_cache=True`. The model is loaded lazily on first use and
downloaded automatically by Hugging Face when missing; `grammophone warmup`
pre-downloads only `model.safetensors`, config files and tokenizer files.

Override with `GRAMMOPHONE_SAGE_MODEL` (and optionally
`GRAMMOPHONE_SAGE_TOKENIZER`). When a repo-local `.cache/huggingface`
directory exists it is used as the cache; otherwise the normal Hugging Face
cache is used. Set `GRAMMOPHONE_HF_CACHE` to force an explicit cache path.

### Punctuation weights

Weights are not bundled or hardcoded. Resolution order:

1. `--weights-dir` or `GRAMMOPHONE_WEIGHTS_DIR` (extracted directory).
2. `~/.cache/grammophone/punct-v1/` if complete (`.complete` marker with sha256).
3. `--weights-url` or `GRAMMOPHONE_WEIGHTS_URL` (`.tar.gz`), with optional
   `GRAMMOPHONE_WEIGHTS_SHA256` verification, extracted into the cache.
4. Otherwise punct is disabled with one clear log message and the run continues.

Archive layout: `config.json`, `model.safetensors` (fp16), tokenizer files,
`labels.json`. Build an archive and print its sha256:

```bash
python scripts/pack_weights.py path/to/weights_dir -o punct-v1.tar.gz
export GRAMMOPHONE_WEIGHTS_URL=https://example.com/punct-v1.tar.gz
export GRAMMOPHONE_WEIGHTS_SHA256=<printed sha256>
```

The XLM-RoBERTa model preprocessing is isolated in
`grammophone/modules/punct_model.py:_build_model_inputs` with a `# VERIFY:`
error until the training-time inference snippet is plugged in.

### Stanza

Stanza Russian (`tokenize,pos,lemma,depparse`) is downloaded at first use and
by `grammophone warmup`. Runtime verification checks sentence/word counts and
logs the feature keys found (`Case`, `Gender`, `Number`, `Person`, `VerbForm`,
`Tense`, etc.). Rules needing Stanza are skipped when it is unavailable.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `OPENROUTER_API_KEY` | Enables OpenRouter decisions backend (primary) |
| `ROUTERAI_API_KEY` | Enables RouterAI decisions backend (fallback) |
| `GRAMMOPHONE_ROUTERAI_BASE_URL` | RouterAI base URL (default `https://routerai.ru/api/v1`) |
| `GRAMMOPHONE_ROUTERAI_DECISIONS_MODEL` | RouterAI decisions model slug (verify in catalog) |
| `GRAMMOPHONE_CHAT_MODEL` | Enables optional chat backend when set |
| `GRAMMOPHONE_CHAT_BASE_URL` | Chat base URL (default `https://api.openai.com/v1`) |
| `GRAMMOPHONE_CHAT_API_KEY` / `OPENAI_API_KEY` | Chat backend key |
| `GRAMMOPHONE_LLM_BACKEND` | Default backend mode (`auto`, `openrouter`, `routerai`, `chat`, `none`) |
| `GRAMMOPHONE_PRICE_IN_<NAME>` / `GRAMMOPHONE_PRICE_OUT_<NAME>` | USD per 1M tokens override (e.g. `OPENROUTER`) |
| `GRAMMOPHONE_WEIGHTS_DIR` | Extracted punct weights directory |
| `GRAMMOPHONE_WEIGHTS_URL` | Punct weights archive URL |
| `GRAMMOPHONE_WEIGHTS_SHA256` | Expected archive sha256 |
| `GRAMMOPHONE_SAGE_MODEL` | SAGE HF repo override |
| `GRAMMOPHONE_SAGE_TOKENIZER` | SAGE tokenizer HF repo override |
| `GRAMMOPHONE_HF_CACHE` | Explicit Hugging Face cache directory |

Default pricing for decisions backends is $0.10 per 1M input tokens, $0 output.
The budget cap is applied to the USD estimate; when the next estimate would
exceed the remaining budget, the request is skipped and spans are marked
`skipped-budget`.

## LLM arbitration

Ambiguous rules (`tsya` fallback/ambiguity, `nn.generic`, `conj_split`,
`conj_fused`, `agree.adj_noun`, `agree.subj_verb`, `gov.prep_case`) and SAGE
lexeme spans are collected as W-frame spans. One request per sentence (or per
`--group-sentences N` group) carries up to 40 questions; answers choose
`keep` or `altN`. Without any configured/working backend the run is local-only
and ambiguous spans are not applied. Backends are marked dead for the run on
400-after-STATE_KEY-retry, 401, 402, 403, 404, or 3 consecutive network/5xx
failures, then the next backend is tried.

## Synthetic evaluation

`error_generator.py` is the error source. Build synthetic corrupted text and
gold M2 (500 sentences, seeded):

```bash
python scripts/make_synthetic_gold.py --count 500 --seed 42
grammophone eval --pred out.m2 --gold examples/synthetic.gold.m2
```

`grammophone eval` prints P/R/F1/F0.5 overall, per type (slug) and per source
(using `--debug-json`). Matching ignores type and noop lines.

## Troubleshooting

- **`punct module disabled: set GRAMMOPHONE_WEIGHTS_URL or --weights-dir`**:
  punct weights are not configured. Set one of those; the rest of the pipeline
  still works.
- **`PunctModel preprocessing is not verified`**: plug the training-time
  punctuation inference snippet into `punct_model.py:_build_model_inputs`.
- **LLM items FAIL in `doctor`**: expected without keys. Check with
  `grammophone probe --llm-backend auto`; the run falls back to local-only.
- **SAGE download slow or cache dir full**: set `GRAMMOPHONE_HF_CACHE` to a
  disk with ~8 GB free, or run `grammophone warmup`.
- **Stanza unavailable**: rules requiring Stanza are skipped; `tsya` still has
  context-trigger fallback, `caps.sent_start` and `nn.short_participle` work.
- **Model/backend failure mid-run**: logged and skipped; output M2 remains valid.
