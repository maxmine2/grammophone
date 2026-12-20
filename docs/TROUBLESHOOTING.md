# Troubleshooting

## Reading `grammophone doctor`

`doctor` prints one `[PASS]` or `[FAIL]` line per item:

| Item | Meaning of FAIL | What to do |
| --- | --- | --- |
| `versions` | usually always PASS (missing package listed as `missing`) | reinstall dependencies / restart runtime |
| `gpu/vram` | CUDA unavailable; CPU mode is reported as PASS with a note | use a T4 runtime for speed |
| `punct weights` | no complete weights dir/cache and no configured URL | set `GRAMMOPHONE_WEIGHTS_URL` (and `GRAMMOPHONE_WEIGHTS_SHA256`) or `--weights-dir`; pipeline still works without punct |
| `stanza` | Stanza Russian could not load | check network/disk; rules needing Stanza are skipped, `tsya` has trigger fallback |
| `llm openrouter` | `OPENROUTER_API_KEY` missing or request failed | set key or ignore (local-only mode) |
| `llm routerai` | `ROUTERAI_API_KEY` missing or request failed | set key or ignore |
| `llm chat` | `GRAMMOPHONE_CHAT_MODEL` missing or request failed | set chat env vars or ignore |

`doctor` exits 0 even when optional items FAIL. Only invalid input files or unwritable
output paths abort a normal run.

## Re-running `probe`

```bash
grammophone probe --llm-backend auto
grammophone probe --llm-backend openrouter
```

Probe sends one tiny sample question to each configured backend and prints HTTP status,
the STATE_KEY that worked, raw JSON, parsed result, and estimated cost. Live schemas and
STATE_KEY observations are currently **unverified** in this repo (see
[LLM_BACKENDS.md](LLM_BACKENDS.md)); record real outputs in `HANDOFF.md` when available.

## Common failures

- **`punct module disabled: set GRAMMOPHONE_WEIGHTS_URL or --weights-dir`**
  Punct weights are unconfigured. Set `GRAMMOPHONE_WEIGHTS_URL` (+ optional sha) or
  `--weights-dir`; the rest of the pipeline runs normally.
- **`PunctModel preprocessing is not verified`**
  The real punctuation model needs the training-time inference snippet in
  `src/grammophone/modules/punct_model.py:_build_model_inputs`. Until plugged in, punct is
  skipped with a logged warning.
- **LLM requests all FAIL / local-only**
  No keys configured or all backends marked dead (400 after STATE_KEY retry, 401, 402, 403,
  404, or 3 consecutive network/5xx). Ambiguous spans are not applied; use `--llm-backend`
  or check keys/probe. The run still succeeds.
- **Budget cap reached (`skipped-budget`)**
  The next estimated request cost exceeds the remaining `--budget-usd`. Raise the cap or
  reduce input; spans are marked `skipped-budget` in debug JSON.
- **Stanza unavailable**
  Rules with `needs` including `stanza` are skipped; `caps.sent_start`,
  `nn.short_participle`, `caps`/pairs rules and fallback `tsya` still work. Warmup
  downloads Stanza Russian models.
- **SAGE download slow / cache disk full**
  SAGE v1.1.0 safetensors is ~6.96 GB. Set `GRAMMOPHONE_HF_CACHE` to a disk with enough
  space or run `grammophone warmup`. In `HANDOFF.md` a local network stall was resumed
  manually; the code relies on HF auto-download/resume.
- **`examples/sample.txt` missing on fresh Colab**
  The notebook's first cell clones the repo to `/content/grammophone` and installs it
  editable, so `examples/` and `tests/` are available at `/content/grammophone/...`.
  Place input `*.txt` files in `/content` or point `INPUT_PATH` at a Drive path.
- **Weights download sha mismatch**
  `ensure_weights` retries 3 times, then logs `punct weights unavailable ...; punct disabled`.
  Verify `GRAMMOPHONE_WEIGHTS_SHA256` matches the sha printed by `scripts/pack_weights.py`.
- **Report shows `LLM cost: $0.000000`**
  The debug JSON had no `llm_cost_usd` or no LLM was called (local-only / `--llm-backend none`).
- **Debug JSON not written**
  Logged and skipped (fail-soft); check the path is writable.

## Where to look next

- [ARCHITECTURE.md](ARCHITECTURE.md) — frames, alignment, merge, failover.
- [WEIGHTS.md](WEIGHTS.md) — weights layout and resolution order.
- [CONFIGURATION.md](CONFIGURATION.md) — CLI defaults and env vars.
- [EVALUATION.md](EVALUATION.md) — metrics and synthetic evaluation.
- [HANDOFF.md](../HANDOFF.md) — known deviations and unverified live findings.
