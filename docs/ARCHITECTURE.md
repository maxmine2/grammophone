# Architecture

## Pipeline stages (9)

```mermaid
flowchart TD
    A["1 preprocess<br/>read UTF-8, razdel sentences/tokens, protected_o"] --> B["2 spelling (SAGE)<br/>diff ops + filters -> W tokens & O/W segments"]
    B --> C["3 context<br/>pymorphy cache + Stanza parse of W"]
    C --> D["4 propose<br/>punct (W) + rules (W)"]
    D --> E["5 collect ambiguous spans<br/>SAGE lexeme + tsya ambiguous + nn.generic/pairs/agree/gov"]
    E --> F["6 LLM arbitration<br/>budget-capped, choices keep/altN"]
    F --> G["7 merge in W<br/>rules det > punct > rules arbitrated > sage-lexeme"]
    G --> H["8 W->O conversion<br/>bmap + supersede SAGE segs + add remaining SAGE edits"]
    H --> I["9 write M2 / text / debug JSON"]
```

Stage details:

1. **Preprocess** (`textproc.py`): read UTF-8 with `errors="replace"`; strip lines, skip
   empty; `razdel.sentenize` + `razdel.tokenize`; protected token indices are URL/e-mail,
   `@x`/`#x`, tokens with Latin letters, tokens with digits.
2. **Spelling** (`modules/spelling.py`, `modules/sage_model.py`): SAGE corrects each
   sentence; `difflib.SequenceMatcher` opcodes on razdel tokens are filtered by the §6
   rules 1–9. Accepted ops become SAGE segments; rejected/arbitrated ops stay EQ; known
   lexeme swaps become pending spans.
3. **Context** (`modules/context.py`): one `SentenceCtx` per W sentence with tokens,
   protected W indices, cached `pymorphy` parses, and optional Stanza arrays
   (`upos`, `lemma`, `feats`, `head` with `-1` root else 0-based, `deprel`, `children`).
4. **Propose** (`modules/punct.py`, `modules/rules_stage.py`): punctuation edits from
   predictions and registered rule edits, all in the W frame.
5. **Collect ambiguous spans**: spans from SAGE lexeme arbitration and ambiguous rules
   (`tsya` both/none-valid, `nn.generic`, `conj_split`/`conj_fused`, `agree.*`, `gov.*`).
6. **LLM arbitration** (`llm/arbiter.py`): one question per span; up to 40 questions per
   request; answers `keep` or `altN`; accepted spans become W-frame replace edits marked
   `ambiguous=True`. No configured backend => local-only, no edits.
7. **Merge** (`merge.py`): candidates sorted by `(source_priority, -conf)`; greedy accept;
   overlap or two insertions at the same boundary conflict. Priorities by default:
   `rules_det=40`, `punct=30`, `rules_arbitrated=20`, `sage_lexeme=10`.
8. **W→O conversion** (`align.py`): convert merged W edits through `bmap`, supersede SAGE
   segments fully covered by a converted edit, drop partial overlaps, add remaining SAGE
   edits as O edits, sort and resolve overlaps with warnings.
9. **Write** (`m2.py`, `pipeline.py`): M2 (`--format m2|both`), detokenized text
   (`--format text|both`), and debug JSON when requested. `report.py` renders HTML from
   debug JSON + input.

## Batch processing and model lifetime

`grammophone INPUT [INPUT ...] -o OUT_DIR` processes multiple files in one process.
`PipelineSession` keeps the punct model, SAGE model, Stanza pipeline, LLM manager and
shared LLM budget alive across files and releases the neural models once when the batch
finishes. With multiple inputs, `-o` is a directory and each input writes
`<stem>.m2`/`<stem>.txt`; `--debug-json` gets a per-input stem.

## O vs W frames and segment/boundary mapping

- **O frame**: original sentence tokens (`Sentence.o_tokens`); M2 `S` lines print O tokens.
- **W frame**: O after accepted SAGE spelling edits. All non-spelling modules propose edits
  in W.
- `Seg(o0, o1, w0, w1, kind)` with `kind` in `{"EQ", "SAGE"}`. Segments are contiguous in
  both frames; `EQ` segments have equal lengths and identical tokens.
- `bmap[k]` maps W boundary `k` to an original boundary (or `None` if ambiguous):
  - EQ segment: `bmap[t] = o0 + (t - w0)`.
  - SAGE segment: `bmap[w0] = o0`, `bmap[w1] = o1`, interior boundaries `None`.
  - For SAGE segments that are pure insertions (`o0 == o1`) or pure deletions
    (`w0 == w1`), both `w0` and `w1` are set to `None`.
- `w_edit_to_o`: insertions map through `bmap[start]` (dropped if `None`); a replace that
  touches a SAGE segment must fully cover it (`start <= S.w0 and S.w1 <= end`) or is
  dropped; covered SAGE segments are superseded. Final O edits are sorted by `(start, end)`;
  insertion at a replace boundary is allowed, overlapping violators are dropped with a
  warning naming both edits.

### Worked example (`tests/test_align.py`)

- `T0 = ["Я", "незнаю", "."]`, `T1 = ["Я", "не", "знаю", "."]`
- accepted merge op: `W = ["Я", "не", "знаю", "."]`
- segments: `EQ(0,1,0,1)`, `SAGE(1,2,1,3)`, `EQ(2,3,3,4)`
- `bmap = [0, 1, None, 2, 3]` (W boundary 3 = after "знаю" maps to O boundary 2 = after
  "незнаю")
- punctuation insertion after "знаю" at W boundary 3 → O `Edit(2, 2, [","])`
- an insertion at W boundary 2 (inside the SAGE segment) is dropped (`bmap[2] is None`)
- a rule edit covering W `[1, 3)` converts to O `[1, 2)` and supersedes the SAGE segment
- a rule edit half-covering W `[1, 2)` is dropped; the SAGE edit remains
- a pure-insertion SAGE segment sets both adjacent W boundaries to `None` (unsafe)

## Module list

| File | Role |
| --- | --- |
| `src/grammophone/types.py` | `Edit`, `Sentence`, `Span`, frame constants |
| `src/grammophone/config.py` | `Config`, defaults, CSV/punct-label parsers |
| `src/grammophone/textproc.py` | Read/tokenize, protected tokens, norm/noise filters |
| `src/grammophone/align.py` | `Seg`, `OpDecision`, `Alignment`, `bmap`, W→O, validation |
| `src/grammophone/modules/sage_model.py` | SAGE v1.1.0 lazy load/generate/download/release |
| `src/grammophone/modules/spelling.py` | §6 opcode filters, W/segments, batched correction |
| `src/grammophone/modules/punct_model.py` | XLM-R wrapper; first-subtoken preprocessing and full-token prediction |
| `src/grammophone/modules/punct.py` | Punct edit generation, thresholds, labels, slugs |
| `src/grammophone/modules/context.py` | `SentenceCtx`, pymorphy cache, Stanza loader/verify |
| `src/grammophone/modules/rules_registry.py` | `RuleSpec`, `@register`, registry |
| `src/grammophone/modules/rules/*.py` | caps, tsya, nn, pairs, agreement, government, affixes, signs, pol, negation, hyphens, phrases, commas |
| `src/grammophone/modules/rules_stage.py` | Builds contexts, runs rules, splits det/spans |
| `src/grammophone/merge.py` | Priority/confidence greedy merge |
| `src/grammophone/llm/*.py` | base, decisions, chat, manager, prompts, arbiter, diagnostics |
| `src/grammophone/budget.py` | Price env overrides, estimate, cap/charge |
| `src/grammophone/weights.py` | Resolution order, download, sha256, safe extract, marker |
| `src/grammophone/pipeline.py` | Orchestrates the 9 stages |
| `src/grammophone/session.py` | `PipelineSession`: reuses models/LLM state across files |
| `src/grammophone/evaluate.py` | P/R/F1/F0.5 overall/per-type/per-source |
| `src/grammophone/m2.py` | M2 read/write, apply edits, detokenize, debug/output writers |
| `src/grammophone/report.py` | HTML diff/counts/candidates/cost report |
| `src/grammophone/colab_helpers.py` | Thin notebook helpers (CLI runner, tables, secrets) |
| `src/grammophone/cli.py` | CLI entry points and subcommand dispatch |

## Failure modes and fail-soft behavior

- **SAGE** unavailable/inference error: logged, returns original texts; spell stage leaves
  W == O (EQ segment).
- **Stanza** load/parse failure or count mismatch: logged; `ctx.stanza=None` for affected
  sentences; rules requiring Stanza are skipped; `tsya` still has trigger fallback.
- **Punct weights missing**: one clear error (`punct module disabled: ...`); punct stage
  skipped; pipeline continues. Model/preprocess failure is logged and skipped.
- **Rule errors**: caught per rule; logged; other rules continue.
- **LLM**: missing keys => empty backend list => local-only; HTTP/network failures fail
  over; once all dead/absent => local-only; spans marked `arbitrated-no`/`skipped-budget`.
- **Debug JSON write failure**: logged and skipped.
- Only invalid input file / unwritable output path abort the CLI (non-zero exit).
- Full pytest suite is the guard: `pytest -q`.

## LLM failover order

`auto` builds ordered backends from env:

1. `openrouter` DecisionsBackend if `OPENROUTER_API_KEY`.
2. `routerai` DecisionsBackend if `ROUTERAI_API_KEY`.
3. `chat` ChatBackend if `GRAMMOPHONE_CHAT_MODEL`.

Per request, manager tries alive backends in that order. Marked dead for the rest of the
run on HTTP 400 (after STATE_KEY retry), 401, 402, 403, 404, or 3 consecutive network/5xx
failures. If none remain, requests are local-only (no exception).
