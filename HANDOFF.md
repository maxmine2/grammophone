# HANDOFF — grammophone v1.0

## Milestone status

| Milestone | Status | Notes |
| --- | --- | --- |
| M0 audit | done | 41 slugs extracted from `error_generator.py`; table accepted by user. |
| M1 types/textproc/m2/evaluate/cli | done | Identity pipeline, M2 reader/writer, eval, CLI, 30 tests. |
| M2 align + spelling | done | SAGE v1.1.0 works live; W/O alignment and §6 filters tested (rules 1–9). |
| M3 punct + weights + merge | partial | Weights resolver/downloader/packer, edit generation, merge and pipeline integration done and tested with stubs. Real XLM-R preprocessing is NOT adapted: the training-time inference snippet was never supplied; `punct_model._build_model_inputs` raises a `# VERIFY:` error, so real punct is disabled until the snippet is pasted. |
| M4 context + registry + det rules | done (live Stanza not exercised) | Stanza lazy loader, verification, head conversion, registry, `caps.sent_start`, `tsya`, `nn.short_participle` implemented and tested; live Stanza run was not performed on this machine (no `stanza_resources`). |
| M5 LLM + budget + probe/doctor + ambiguous rules | done (live LLM not exercised) | Decisions/chat backends, state-key retry, parse_response, failover, budget, arbitration, doctor/probe, all 5 ambiguous rule families and tests done. No API keys were available, so live schemas/STATE_KEY were not observed. |
| M6 synthetic + eval + README + warmup + tag | done (fresh Colab not run) | Synthetic 500 sentences generated; README/env table/troubleshooting written; warmup prints sizes/times for SAGE/Stanza/punct; commit `32c7047` tagged `v1.0` and pushed. Fresh Colab `DONE WHEN` was not executed. |

### Exact smoke command per milestone

- M0: `.\.venv\Scripts\python.exe -c "import ast,re; s=open('error_generator.py',encoding='utf-8').read(); print(len(sorted(set(re.findall(r'type.: .([a-z_]+)', s)))))"` → `41`
- M1: `.\.venv\Scripts\grammophone.exe examples\sample.txt -o $env:TEMP\gm_out.m2 --llm-backend none`
- M2: `.\.venv\Scripts\python.exe -c "import grammophone.modules.spelling as sp; sp.sage_correct=lambda t:list(t); from grammophone.cli import main; raise SystemExit(main(['examples/sample.txt','-o','out_m2.m2','--llm-backend','none']))"`
- M3: `.\.venv\Scripts\grammophone.exe examples\sample.txt -o $env:TEMP\gm_m3.m2 --llm-backend none`
- M4: `.\.venv\Scripts\python.exe -c "import grammophone.modules.spelling as sp, grammophone.modules.context as ctx; sp.sage_correct=lambda t:list(t); ctx.get_stanza_pipeline=lambda device='auto': None; from grammophone.cli import main; raise SystemExit(main(['examples/sample.txt','-o','smoke_m4.m2','--llm-backend','none']))"`
- M5: `.\.venv\Scripts\python.exe -c "import grammophone.modules.spelling as sp, grammophone.modules.context as ctx, grammophone.modules.punct as p; sp.sage_correct=lambda t:list(t); ctx.get_stanza_pipeline=lambda device='auto': None; p.get_model=lambda c: type('S',(),{'predict':lambda self,w:[ [('O',0.0) for _ in x] for x in w]})(); from grammophone.cli import main; raise SystemExit(main(['examples/sample.txt','-o','smoke_m5.m2','--llm-backend','none']))"`
- M6: `.\.venv\Scripts\grammophone.exe eval --pred examples\sample.gold.m2 --gold examples\sample.gold.m2`
- Full suite: `.\.venv\Scripts\python.exe -m pytest -q` → `135 passed`

## Deviations from spec (and why)

1. **SAGE default is v1.1.0, not `sage-fredt5-distilled-95m`.** Per later user request, default is `ai-forever/sage-v1.1.0` with tokenizer `ai-forever/FRED-T5-1.7B`, `<LM>` prefix, `T5ForConditionalGeneration`, `use_safetensors=True`, `use_cache=True`, `torch.inference_mode()`. `GRAMMOPHONE_SAGE_MODEL`/`GRAMMOPHONE_SAGE_TOKENIZER` override; non-v1.1 models use the older raw-sentence template.
2. **SAGE split into `modules/sage_model.py` and re-exported by `modules/spelling.py`** to respect the <300-line file rule. `spelling.sage_correct` remains patchable.
3. **SAGE cache directory hook.** `cache_dir_arg()` uses `GRAMMOPHONE_HF_CACHE`, else a repo-local `.cache/huggingface` if it exists, else normal HF cache. Added to fit the model (~7 GB) on this Windows machine where C: was small; `.cache` is gitignored.
4. **Punctuation preprocessing not adapted (M3 partial).** The training-time inference snippet was never provided. `punct_model._build_model_inputs` is the single isolated function with `# VERIFY:` and a clear `RuntimeError`; no guessed preprocessing. Real `PunctModel` loads labels/tokenizer/model and predicts per sentence, but cannot run until this function is replaced. Punctuation batching is batch-32 loop but calls `_predict_sentence` one sentence at a time (not padded tensor batches).
5. **Punct `--punct-labels` parsing.** A bare `","` is special-cased because comma is also the list separator (`parse_punct_labels`). Supports `,`, `.,`, `,;`, etc.
6. **Punct gap handling is slightly stricter.** Any gap with more than one token is skipped (spec said >1 punct tokens); last gap skipped unless `"."` is enabled; unknown label slugs map to `punct.other`.
7. **`--disable` applies to both `edit.type` and `edit.source`**, and is also applied after W→O conversion to final SAGE/rules edits (spec said before merge). `--modules` disables whole stages.
8. **`tsya` registration/fallback.** Registered `kind="det", needs=("pymorphy",)` because Stanza is optional: with Stanza it re-parses both variants; without Stanza it uses the §9 context triggers. Ambiguous both/none-valid cases return `ambiguous=True` edits that are collected as spans and only applied after LLM arbitration.
9. **Pair slugs.** Implemented as two registered rules `conj_split` and `conj_fused` (M0 table slugs) with trigger `"pairs"`, instead of one slug named `pairs`.
10. **`caps.sent_start` checks token 0 only.** A lowercase word after an opening quote is not capitalized because `textproc.is_noise_edit` only permits case-only edits at `start == 0`.
11. **Rule heuristic choices.** `agree.adj_noun` requires head POS `NOUN` (skips `PROPN` as required), compares only features present on both sides, uses first matching pymorphy parse. `agree.subj_verb` assumes 3rd person when subject Person is absent. `gov.prep_case` follows UD convention: finds ADP child with deprel `case` of the NOUN/PRON (spec wording read as relation via deprel `case`); uses first pymorphy parse and up to 3 allowed cases in table order.
12. **Rule registry order** follows import order in `modules/rules/__init__.py` (agreement, caps, government, nn, pairs, tsya).
13. **Merge conflict definition** matches align: overlapping ranges, insertion strictly inside a replace, or two insertions at the same boundary conflict; insertion at replace boundary is allowed. Tie-break beyond `(priority, -conf)` is stable input order; result is sorted by `(start, end)`.
14. **LLM chat env names were not specified by the spec.** Chosen: `GRAMMOPHONE_CHAT_BASE_URL` (default `https://api.openai.com/v1`), `GRAMMOPHONE_CHAT_API_KEY` with fallback `OPENAI_API_KEY`, `GRAMMOPHONE_CHAT_MODEL`; path `/chat/completions`; retry once without `response_format` on HTTP 400 mentioning it.
15. **Explicit `--llm-backend openrouter|routerai|chat` only includes backends whose env credentials are configured**; missing key => empty list => local-only. `doctor` still prints a FAIL line for each of the three names.
16. **Budget estimate is conservative** (`ceil(chars/2)` input tokens), charged per attempt; `Budget.charge` clamps at cap. `skipped-budget` returns before calling a backend. Prices default $0.10/M input, $0/M output; env `GRAMMOPHONE_PRICE_IN_<NAME>` / `_OUT_<NAME>`.
17. **Debug candidates.** Accepted candidates are regenerated from final O-frame edits (`status="accepted"` or `"arbitrated-yes"` if `ambiguous`); rejected/threshold/budget/keep candidates come from stages. Punct accepted candidates are matched against kept W edits to mark merge-conflict/disabled drops.
18. **Per-type eval interpretation.** Matching identity is `(sent_idx,start,end,tuple(repl))` ignoring type globally; per-type rows compare only pred edits of that type against gold edits of that type, so a type mismatch is TP overall but FP/FN in per-type rows. Per-source recall uses global gold denominator.
19. **Detokenization** also suppresses spaces before closing brackets `) » ”` (spec only listed punctuation and opening brackets).
20. **Synthetic data** uses a built-in 70-sentence clean corpus (no `wiki.txt` exists), cycles it to 500 sentences, and shuffles error_generator rules per sentence to improve slug coverage. Diff-to-error slug matching falls back to `"spell"` for unmatched regions; generated 440 edits across 21 slugs (includes `spell`).
21. **Warmup** loads Stanza via `context.get_stanza_pipeline` (download+load), prints FAIL if punct weights are unconfigured, and returns 0 even on failed steps. `download_sage()` uses HF `snapshot_download` with allow_patterns so only `model.safetensors`/configs/tokenizer are fetched (not the duplicate 7 GB `pytorch_model.bin`).
22. **Doctor** always prints LLM entries for openrouter/routerai/chat; unconfigured => FAIL; returns 0 regardless. CUDA unavailable prints PASS CPU mode.
23. **Extra files outside the listed layout** were added to keep every file <300 lines: `modules/sage_model.py`, `modules/punct_model.py`, `modules/rules_stage.py`, `llm/arbiter.py`, `llm/diagnostics.py`; output/debug writers moved into `m2.py`.
24. **SAGE accepted edits use type `"spell"`**; the M0 idea of classifying SAGE edits into generator slugs was not implemented. Generator slugs like `e_yo`, `upper_lower`, `ii_ie_prep`, `name_translit`, `adv_split`, `adv_fused` have no registered auto rule (e_yo skipped by design; low-precision M0 defaults OFF).
25. **Long-sentence windowing (§ pipeline >60 words with 10 overlap) was not implemented**; config has `max_window_words=60`, `window_overlap=10` but unused.
26. **Model lifecycle:** SAGE and punct models are released after their stage (`gc`/CUDA cache); Stanza pipeline stays cached for the process. Pymorphy has separate lazy singletons in `spelling.py` and `context.py` (loaded twice in a process).
27. **Version** set to `1.0.0` in `pyproject.toml` and `grammophone.__version__`; `requirements.txt` retained with original `openai` line.
28. **Tag/commit:** release commit `32c7047` and annotated tag `v1.0` were pushed to `origin`; HANDOFF.md is committed after the tag (tag points one commit earlier).

## Known bugs / failing tests

- **Failing pytest tests: none.** Command: `.\.venv\Scripts\python.exe -m pytest -q` → `135 passed in 5.95s`.
- **Real punct model cannot run.** Reproduce:
  `.\.venv\Scripts\python.exe -c "from grammophone.modules.punct_model import _build_model_inputs; _build_model_inputs(None, ['Он'], 128)"`
  Output: `RuntimeError: PunctModel preprocessing is not verified: training-time inference snippet not provided; implement _build_model_inputs (word splitting, first-subtoken rule, label order).`
- **No punct weights configured in this environment.** Real CLI logs: `ERROR grammophone.weights: punct module disabled: set GRAMMOPHONE_WEIGHTS_URL or --weights-dir` and continues.
- **Live LLM/Stanza paths are unverified.** No API keys or `stanza_resources` were present; `probe --llm-backend none` prints `no configured LLM backends (local-only mode)`.
- **Operational download issue:** first `download_sage()` via HF xet stalled at 0 bytes; with `HF_HUB_DISABLE_XET=1` it reached 5.95 GB then stalled. The file was resumed manually via HTTP Range and installed into `.cache/huggingface` using a hardlink; code still relies on HF resume/auto-download. On fresh Colab this should normally work, but is a known network risk.
- **Fresh Colab `DONE WHEN` not executed.** In particular `grammophone examples/sample.txt` assumes `examples/` exists in cwd; `pip install git+...@v1.0` installs the package but does not place repo `examples/` in `/content`. A git clone or absolute path may be needed on a fresh Colab.
- **Long-sentence (>60 word) windowing not implemented** (see deviation 25).

## Real findings

- **SAGE input format used (verified from model card + live run):** model `ai-forever/sage-v1.1.0`; tokenizer `ai-forever/FRED-T5-1.7B`; prefix `<LM>` prepended to every sentence; tokenizer call `max_length=None, padding="longest", truncation=False, return_tensors="pt"`; `T5ForConditionalGeneration` loaded with `use_safetensors=True`; `generate(use_cache=True, max_length=int(input_ids_len * 1.5))`; `torch.inference_mode()`; `batch_decode(skip_special_tokens=True)`. Live result: `['Првет какдила', 'Сабачий дом, ...']` → `['Привет, как дела?', 'Собачий дом, где собака прививается, сегодня закрыт.']`. Downloaded `model.safetensors` size 6,961,484,928 bytes into repo-local `.cache/huggingface`.
- **Stanza feature keys seen:** live Stanza was not run (no `stanza_resources`). The runtime verification code/log and tests only saw synthetic keys in stub docs: `Case`, `Gender`, `Number` (stanza stub); code parses any `Key=Value` pairs from `word.feats` and logs the actual set on first live parse. Head conversion verified on stub: Stanza `0` root / 1-based heads → `-1` root / 0-based.
- **LLM backend response schemas from probe:** no live probe (no keys). Fake HTTP fixtures verified parser support for: bare string choice; `{choice|value|answer|selected|label, confidence|conf|probability|prob|score}`; option→probability maps and `scores`/`probabilities` containers; list of `{label|id|choice, score|probability}`. Chat: fenced JSON, JSON with prose garbage, `response_format` retry; usage read from `usage.prompt_tokens` or `input_tokens`/`inputTokens`/`promptTokens`.
- **STATE_KEY accepted:** live unknown. Fake-HTTP tests observed: `state` accepted directly with HTTP 200; on HTTP 400 `"Unknown field: state"` retry with `input` accepted and remembered; subsequent requests use `input` first. If both fail HTTP 400 after retry, backend is marked dead for the run.

## Current config defaults

- `version = 1.0.0`
- `modules = ("spelling", "punct", "rules")`
- `disabled = ()`
- `punct_labels = (",",)`; `t_ins=0.60`, `t_del=0.85`, `t_rep=0.85`
- `budget_usd = 0.05`; input price $0.10/M, output $0/M (`openrouter`, `routerai`, fallback default)
- `batch_size = 32`; `max_window_words = 60` (unused); `window_overlap = 10` (unused); `group_sentences = 1`
- `source_priorities = {rules_det: 40, punct: 30, rules_arbitrated: 20, sage_lexeme: 10}`
- SAGE default model `ai-forever/sage-v1.1.0`, tokenizer `ai-forever/FRED-T5-1.7B`, env overrides; fallback model only via env
- Punct weights cache `~/.cache/grammophone/punct-v1` with `.complete` sha256 marker; download retries 3; timeout `(30, 120)`
- Registered rule slugs (all `default_on=True`): `caps.sent_start` (det), `tsya` (det + ambiguous cases), `nn.short_participle` (det), `nn.generic` (ambiguous), `conj_split` (ambiguous), `conj_fused` (ambiguous), `agree.adj_noun` (ambiguous, stanza), `agree.subj_verb` (ambiguous, stanza), `gov.prep_case` (ambiguous, stanza)
- Punct slugs: `,`→`punct.comma`, `.`/`!`/`?`/`…`→`punct.terminal`, `—`/`–`/`-`→`punct.dash`, `:`→`punct.colon`, `;`→`punct.semicolon`, fallback `punct.other`

## File map

- `.gitignore` — ignores Python caches, `.cache`, `.venv`, `internal/`, build artifacts.
- `LICENSE` — MIT license.
- `README.md` — install, Colab snippet, CLI/options, env table, models/weights, troubleshooting, synthetic eval.
- `pyproject.toml` — setuptools src layout, dependencies, `grammophone` entry point, version 1.0.0.
- `requirements.txt` — original repo requirement (`openai`).
- `error_generator.py` — user's Russian error generator (41 corruption slugs), source for synthetic data and M0 audit.
- `yandex_spellchecker.py` — original Yandex speller helper (not used by grammophone pipeline).
- `examples/sample.txt` — sample Russian input (4 sentences incl. typo and URLs/emails).
- `examples/sample.gold.m2` — gold M2 for sample (comma insertions + `unstressed_dict` fix).
- `examples/synthetic.txt` — 500 seeded corrupted sentences generated from `error_generator.py`.
- `examples/synthetic.gold.m2` — gold M2 for synthetic text (440 edits, 21 slugs).
- `scripts/make_synthetic_gold.py` — builds clean→corrupted text + token-diff gold M2 with generator slugs.
- `scripts/pack_weights.py` — validates required weights files, packs `.tar.gz` at root, prints sha256.
- `src/grammophone/__init__.py` — package version (`1.0.0`).
- `src/grammophone/types.py` — `Edit`, `Sentence`, `Span` dataclasses and frame constants.
- `src/grammophone/config.py` — `Config`, default modules/labels/priorities, CSV and punct-label parsers.
- `src/grammophone/logging_utils.py` — logging setup and logger helper.
- `src/grammophone/textproc.py` — UTF-8 reading, razdel sentence/token splitting, protected tokens, norm/noise filters.
- `src/grammophone/align.py` — `Seg`, `OpDecision`, `build_W`, `bmap`, `Alignment`, W→O conversion, superseding, overlap validation.
- `src/grammophone/m2.py` — M2 format/writer/reader, edit apply, detokenize, text output, output/debug writers.
- `src/grammophone/evaluate.py` — edit-level P/R/F1/F0.5 overall, per type, per source.
- `src/grammophone/merge.py` — W-frame priority/confidence greedy merge and conflict rules.
- `src/grammophone/weights.py` — weights directory/env/cache/URL resolution, sha256 verify, safe tar extraction, `.complete` marker.
- `src/grammophone/budget.py` — USD price env overrides, conservative token estimate, cap/charge tracking.
- `src/grammophone/pipeline.py` — whole-document stages: preprocess → spelling → rules/context → punct → arbitration → merge → W→O → outputs.
- `src/grammophone/cli.py` — main pipeline CLI, `warmup`, `doctor`, `probe`, `eval`, argument/config mapping.
- `src/grammophone/modules/__init__.py` — modules package marker.
- `src/grammophone/modules/sage_model.py` — SAGE v1.1.0 loader, auto-download/warmup helper, generation, release.
- `src/grammophone/modules/spelling.py` — §6 opcode filters, W/segments build, SAGE candidate debug, batched correction.
- `src/grammophone/modules/punct_model.py` — XLM-R token-classifier wrapper; `_build_model_inputs` `# VERIFY:` placeholder; predict/release.
- `src/grammophone/modules/punct.py` — punctuation edit generation from predictions, thresholds/labels/slugs, stage with fail-soft.
- `src/grammophone/modules/context.py` — `SentenceCtx`, morph cache, Stanza lazy loader, batch parse, head/feats verification.
- `src/grammophone/modules/rules_registry.py` — `RuleSpec`, `@register`, registry accessors.
- `src/grammophone/modules/rules/__init__.py` — imports all rule modules to register slugs.
- `src/grammophone/modules/rules/caps.py` — `caps.sent_start`.
- `src/grammophone/modules/rules/tsya.py` — `tsya` triggers + Stanza re-parse + ambiguity.
- `src/grammophone/modules/rules/nn.py` — `nn.short_participle` (det) and `nn.generic` (ambiguous).
- `src/grammophone/modules/rules/pairs.py` — `conj_split`/`conj_fused` fixed pair table.
- `src/grammophone/modules/rules/agreement.py` — `agree.adj_noun`, `agree.subj_verb` ambiguous rules.
- `src/grammophone/modules/rules/government.py` — `gov.prep_case` ambiguous preposition-case rule/table.
- `src/grammophone/modules/rules_stage.py` — builds contexts, runs enabled registry rules, separates det edits/spans/debug.
- `src/grammophone/llm/__init__.py` — llm package marker.
- `src/grammophone/llm/base.py` — `Question`, `BackendResult`.
- `src/grammophone/llm/decisions_backend.py` — decisions POST, STATE_KEY retry/persistence, recursive `parse_response`, usage extraction, parse-failure raw log once.
- `src/grammophone/llm/chat_backend.py` — OpenAI-compatible chat backend, prompt builder, loose JSON parser, response_format retry.
- `src/grammophone/llm/manager.py` — backend construction from env, failover/dead marking, budgeted `ask`.
- `src/grammophone/llm/prompts.py` — span→question criteria/instructions and fragment context.
- `src/grammophone/llm/arbiter.py` — groups spans/sentences (≤40 questions), calls manager, accepts `altN`, debug candidates and cost.
- `src/grammophone/llm/diagnostics.py` — `doctor` PASS/FAIL report and `probe` per-backend request dump.
- `tests/test_align.py` — align invariants, mapping, supersede, boundary drops, overlap validation.
- `tests/test_m2.py` — M2 insert/replace/delete/noop/round-trip, detokenize/apply.
- `tests/test_textproc.py` — norm, protected tokens, preprocess, noise filters.
- `tests/test_evaluate.py` — metrics, per-type, per-source, file round-trip.
- `tests/test_spelling.py` — spelling filters rules 1–9, integration and batching order.
- `tests/test_punct.py` — punctuation edit generation, thresholds, gaps, fail-soft, SAGE alignment integration.
- `tests/test_weights.py` — weights resolution, cache marker, fake HTTP download/extract, sha mismatch, unsafe archive.
- `tests/test_pack_weights.py` — archive packing and required files.
- `tests/test_merge.py` — priority ordering, conflicts, boundary insertions, confidence ties.
- `tests/test_context.py` — feats parsing, Stanza verify/head mapping, mismatch/unavailable, contexts/morph cache.
- `tests/test_rules_det.py` — caps/tsya/nn.short 3+3 tests, tsya ambiguity, rules stage/no-stanza.
- `tests/test_rules_nn_pairs.py` — nn.generic and pairs 3+3 tests.
- `tests/test_rules_agree_gov.py` — agree.adj_noun, agree.subj_verb, gov.prep_case 3+3 tests.
- `tests/test_llm.py` — parse_response fixtures, STATE_KEY retry, 402/404 failover, dead backends, budget.
- `tests/test_arbiter.py` — span arbitration choices/keep/budget/local-only, pipeline LLM choice integration.
- `tests/test_diagnostics.py` — probe local-only/fake HTTP, doctor PASS/FAIL, warmup mocked steps.
- `tests/test_cli.py` — identity, formats, debug, eval, stub spelling/punct, caps/tsya CLI smoke.
- `tests/test_synthetic.py` — synthetic generation determinism, token/M2 validity.

## Next 3 tasks (priority order)

1. **Paste/adapt the training-time punctuation snippet** into `modules/punct_model.py:_build_model_inputs`, verify real XLM-R weights inference (batch 32, max 128 subwords, fp16 on CUDA), then pack weights with `scripts/pack_weights.py` and run eval to validate comma precision before enabling other labels.
2. **Live verification on fresh Colab T4:** run `pip install git+...@v1.0` (or clone), `grammophone warmup`, `doctor`, `probe` with real keys; record actual Stanza feature keys, real decisions/chat response schemas and accepted STATE_KEY per backend in this file; fix the fresh-Colab `examples/sample.txt` path issue (bundle/copy example or document clone).
3. **Close remaining spec gaps:** implement >60-word sentence windows (60 words, 10 overlap), verify `--group-sentences N`, add SAGE slug classification per M0 if per-slug synthetic precision needs it, and add live/e2e tests for real punct/Stanza/LLM paths. Also consider deduplicating the two pymorphy singletons and adding retry/resume to `download_sage`.
