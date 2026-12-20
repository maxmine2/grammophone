# Weights

## Punct weights archive layout

The punctuation model archive is a `.tar.gz` with files at the archive root:

- `config.json` — model config
- `model.safetensors` — fp16 weights
- tokenizer files (xlm-roberta tokenizer config/vocab/etc.)
- `labels.json` — label list or id→label map

The target archive is ~808 MiB (per the task brief; not verified in this repo).
No weights URL is stored in the repository.

## Packing an archive with `scripts/pack_weights.py`

```bash
python scripts/pack_weights.py path/to/weights_dir -o punct-v1.tar.gz
```

- Requires `config.json`, `model.safetensors`, and `labels.json` in the source directory.
- Adds all files under the directory with relative archive paths (root files stay at root).
- Prints the sha256 hex digest of the produced `.tar.gz` (stable for the same bytes).

Put the printed digest into `GRAMMOPHONE_WEIGHTS_SHA256` when downloading.

## Resolution order (`weights.ensure_weights`)

1. `--weights-dir` or `GRAMMOPHONE_WEIGHTS_DIR`: an already extracted directory. Accepted
   if it contains the required files (`config.json`, `model.safetensors`, `labels.json`).
2. Default cache `~/.cache/grammophone/punct-v1/`: accepted only if required files exist
   AND a `.complete` marker exists with a non-empty sha256; if an expected sha256 is set,
   the marker must match it (case-insensitive).
3. `--weights-url` or `GRAMMOPHONE_WEIGHTS_URL`: stream-download the `.tar.gz` with
   `requests` (3 retries, progress bar when content-length is present, timeout `(30, 120)`),
   optionally verify sha256 from `GRAMMOPHONE_WEIGHTS_SHA256`, safely extract (rejects
   absolute paths, `..`, links/non-files), check required files, replace cache and write
   `.complete` containing the actual sha256. Extraction uses a temporary directory and
   swaps it into place.
4. Otherwise log one clear error:
   `punct module disabled: set GRAMMOPHONE_WEIGHTS_URL or --weights-dir`
   and continue without punct.

Download/extraction errors are logged and treated as "punct unavailable" (fail soft); the
run still produces valid M2.

## Model loading

- `weights.ensure_weights` returns the resolved directory or `None`.
- `modules/punct.py:get_model` builds `PunctModel(weights_dir, device, batch_size=32,
  max_subwords=384)`; failures log `punct model unavailable` and disable punct.
- `PunctModel` loads `labels.json` (list or id→label dict, else `config.json` `id2label`),
  tokenizer and `AutoModelForTokenClassification` with `local_files_only=True`; fp16 on
  CUDA, `eval()`, `torch.no_grad()`/inference for prediction.
- Preprocessing matches `training_protocol.py`: `is_split_into_words=True`, logits read at
  the first subtoken of each token via `word_ids`, full sentence tokens (punctuation
  included) through `predict_tokens`, and abstention (`O`) for inputs over
  `max_subwords=384`. Side labels (`@before_close`/`@after_close`) fall back to their base
  mark in `generate_punct_edits`; bracket gaps remain skipped as before.

## SAGE weights (separate from punct weights)

SAGE v1.1.0 is a public Hugging Face model downloaded lazy/automatically on first use and
pre-downloaded by `grammophone warmup` using `snapshot_download` with allow-patterns
(`config.json`, `generation_config.json`, `model.safetensors` and tokenizer files only, not
the duplicate `pytorch_model.bin`). Default cache is the normal HF cache; when a repo-local
`.cache/huggingface` exists it is used, or set `GRAMMOPHONE_HF_CACHE`. No weights URL is
hardcoded. See `HANDOFF.md` for the live observed SAGE format and download findings.
