# Development

## Running tests

```bash
python -m pytest -q
```

Current state: `135 passed` before documentation/notebook additions; the docs suite adds
checks for generated docs staleness, notebook validity, relative links and the report CLI.

Regenerate docs / notebook after changes:

```bash
python scripts/gen_docs.py --write
python scripts/gen_docs.py --check
python scripts/make_notebook.py
python scripts/make_notebook.py --check
```

`gen_docs.py --check` exits non-zero if `docs/ERROR_TAXONOMY.md`,
`docs/CONFIGURATION.md`, or `docs/EVALUATION.md` are stale. `make_notebook.py --check`
does the same for `notebooks/grammophone_colab.ipynb`.

## Adding a rule

1. Add a module under `src/grammophone/modules/rules/` or extend an existing one.
2. Decorate the function with the registry:

```python
from grammophone.modules.context import SentenceCtx
from grammophone.modules.rules_registry import register
from grammophone.types import FRAME_W, Edit

@register("my.slug", needs=("pymorphy",), kind="det", default_on=True)
def my_rule(ctx: SentenceCtx) -> list[Edit]:
    return [
        Edit(
            start=0, end=1, repl=["..."], type="my.slug",
            source="rules:my.slug", conf=0.8, frame=FRAME_W,
        )
    ]
```

3. Import the module in `src/grammophone/modules/rules/__init__.py` so registration runs.
4. Rules receive one `SentenceCtx` per W sentence; use `ctx.morph(i)`, `ctx.stanza`
   (arrays + `children(i, deprel)`), `ctx.protected`, `ctx.reparse(tokens)`.
5. Never touch `ctx.protected` tokens; `rules_stage.py` also drops protected edits.
6. Deterministic rules: `kind="det"`, `ambiguous=False` (merge priority `rules_det`).
   Candidate rules: `kind="ambiguous"` or `edit.ambiguous=True` with `alts=[...]`; they
   become spans and only apply after LLM arbitration.
7. Add unit tests with at least 3 positive + 3 negative sentences. Add description/example
   to `RULE_INFO` in `scripts/gen_docs.py`, then run `python scripts/gen_docs.py --write`.

## Adding a slug

- The slug is used as the M2 `type` and rule registry key (`@register(slug, ...)`).
- Set `edit.type=slug` and `edit.source="rules:"+slug` (or module-specific source for
  punct/SAGE).
- Register or map in `modules/rules/__init__.py`, document in `scripts/gen_docs.py`
  `RULE_INFO` / non-registered list, and regenerate docs.
- Add tests (3+3 for rules); check `evaluate.py` per-type output and synthetic gold mapping
  in `scripts/make_synthetic_gold.py` if the slug comes from `error_generator.py`.

## Adding an LLM backend

1. Implement a backend class with `name` and `ask(state_text, questions)` returning
   `grammophone.llm.base.BackendResult` (fields: `ok`, `status_code`, `state_key`,
   `raw_json`, `raw_text`, `answers`, `usage_input_tokens`, `error`, `error_kind`).
2. Use `Question(qid, instructions, criteria)`; criteria keys are the valid option ids.
3. For decisions-style APIs reuse `parse_response` / `extract_input_tokens`; for chat-style
   reuse `parse_json_loose` and the `response_format` retry pattern.
4. Wire env construction in `llm/manager.py:build_backends` (only instantiate when required
   env vars exist) and selected-mode filtering in the same function.
5. Respect failover: return HTTP status/error_kind; `LLMManager` marks backends dead on
   400-after-retry, 401, 402, 403, 404, or 3 consecutive network/5xx; never raise.
6. Add fake-HTTP tests with monkeypatched `requests.post` covering success, STATE_KEY
   retry, failover, dead marking, and no-continuation conditions.
7. Budget: manager estimates before call and charges actual/estimate after; keep cost in
   `AskResult.cost_usd`.
8. Update `docs/LLM_BACKENDS.md`; mark real observations as unverified until probed live.

## Adding a notebook change

Edit cell strings in `scripts/make_notebook.py` / `scripts/gemini_cells.py`, then run it and
commit both scripts and the notebooks. Keep heavy logic in `grammophone.colab_helpers` /
`grammophone.report` instead of notebook cells. Run `nbformat.validate` via the test suite.

## Shipping changes to Colab

```bash
python scripts/ship.py -m "what changed"
```

This regenerates the notebooks, commits all pending changes, pushes the current branch to
`origin`, moves the rolling `latest` tag to the new commit, and prints the Colab URLs. In
Colab, re-run the notebook's first cell: it fetches `REPO_REF` (default `latest`, resolved
to the remote tag if present, else the newest version tag or `main`), resets the checkout
to the fetched commit, and reinstalls the package editable. Use `--dry-run` to preview,
`--no-push` to commit only, `--no-tag` to skip the tag update, or `--no-regen` to skip
notebook regeneration.
