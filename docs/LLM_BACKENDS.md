# LLM backends

## Backends

| Backend | Class | Configuration (env) | Defaults in code |
| --- | --- | --- | --- |
| `openrouter` | `DecisionsBackend` | `OPENROUTER_API_KEY`; model `google/gemini-decision-2`; path `/decisions` | base `https://openrouter.ai/api/v1` |
| `routerai` | `DecisionsBackend` | `ROUTERAI_API_KEY`; `GRAMMOPHONE_ROUTERAI_BASE_URL`; `GRAMMOPHONE_ROUTERAI_DECISIONS_MODEL` | base `https://routerai.ru/api/v1`; model `google/gemini-decision-2` (VERIFY catalog slug) |
| `chat` | `ChatBackend` | `GRAMMOPHONE_CHAT_MODEL` (default `anthropic/claude-haiku-5.5`); `GRAMMOPHONE_CHAT_BASE_URL`; `GRAMMOPHONE_CHAT_API_KEY` or `OPENAI_API_KEY` | by default reuses the decisions provider's API key and base URL (without `/decisions`), so `OPENROUTER_API_KEY`/`ROUTERAI_API_KEY` enable it automatically; path `/chat/completions` |

`--llm-backend {auto,openrouter,routerai,chat,none}` selects mode. Explicit non-auto mode
only returns backends whose env credentials are present; missing credentials => empty list
=> local-only. `GRAMMOPHONE_LLM_BACKEND` appears in the original spec/HANDOFF env table but
is not read by the current CLI (unverified/not wired; use `--llm-backend`).

## DecisionsBackend request/response

POST `{base_url}/decisions` with headers `Authorization: Bearer <key>` and
`Content-Type: application/json`:

```json
{
  "model": "<model>",
  "<STATE_KEY>": "<sentence string>",
  "questions": {
    "qid": {
      "type": "choice",
      "instructions": "...",
      "criteria": {"keep": "...", "alt0": "..."}
    }
  }
}
```

### STATE_KEY auto-detection

- Starts with `"state"` (OpenRouter shape).
- On HTTP 400/422 whose error text mentions `state`, `input`, `required`, or
  `unknown field`, retries once with the other key (`state` ↔ `input`).
- The working key is persisted in memory for that backend and logged once:
  `Decisions backend <name>: STATE_KEY=<key> worked`.

### parse_response

Recursively searches the JSON payload for each qid and accepts: bare choice string;
`{"choice"|"value"|"answer"|"selected"|"label": ...}` with optional confidence/score key;
option→probability dicts (argmax, probability becomes confidence); `scores`/`probabilities`
containers; lists of `{"label"|"id"|"choice", "score"|"probability"}`. On parse failure the
raw JSON is logged once (truncated to 800 chars) and the question is treated as no-answer.

## ChatBackend

- System prompt: careful Russian grammar judge, return only valid JSON.
- User prompt: sentence(s) + questions + criteria; temperature 0.
- For Claude Haiku models, reasoning is disabled: RouterAI gets
  `thinking={"type": "disabled"}` (its unified `reasoning.effort="none"` maps to
  unsupported `thinking.type="between_tools"`), other gateways get
  `reasoning={"enabled": false}`.
- Requests `response_format={"type":"json_object"}`; on HTTP 400 mentioning
  `response_format`, `reasoning`, `thinking` or `between_tools`, retries once
  without those fields.
- Parses `choices[0].message.content` with `parse_json_loose` (fenced ```json blocks, prose
  around a JSON object/array, or plain JSON).

## Batching, arbitration, failover

- Pipeline batches up to 40 questions per request; `--group-sentences N` puts up to N
  consecutive sentences (joined by `\n`) into the state and keeps each question's fragment
  context in its instructions.
- Failover order in `auto`: openrouter decisions → routerai decisions → chat → local-only.
- Backend marked dead for the run on: HTTP 400 after STATE_KEY retry, 401, 402, 403, 404,
  or 3 consecutive network/5xx failures. HTTP 429 is not in the dead-status set.
- Manager never raises; if no live backends remain it returns `status="local-only"` and the
  pipeline leaves ambiguous spans unapplied (`arbitrated-no`).

## Budget math

- Price table per backend: default $0.10 per 1M input tokens, $0.0 output; overridden by
  `GRAMMOPHONE_PRICE_IN_<NAME>` / `GRAMMOPHONE_PRICE_OUT_<NAME>` (NAME uppercase).
- Conservative input-token estimate: `max(1, ceil(total_chars / 2))` over state text,
  question instructions, and criteria JSON.
- Before calling a backend: if `estimate_cost(name, est_tokens) > remaining` the request is
  skipped (`skipped-budget`), no HTTP call is made.
- After a call: charge with response `usage` input tokens if present, else the conservative
  estimate. `Budget.charge` clamps cost so `spent_usd` never exceeds `cap_usd`.
- Total charged across attempts is returned in `AskResult.cost_usd`; pipeline reports it as
  `llm_cost_usd` and prints `cost $...` in the CLI summary.

## Real observed response schemas (from probe)

**Unverified — no live probe was run in this environment because no API keys were
configured.** `grammophone probe --llm-backend none` prints
`no configured LLM backends (local-only mode)`.

Fake-HTTP tests in `tests/test_llm.py` verified the parser handles these fixture shapes:

- bare string: `{"q0": "alt0"}`
- dict choice: `{"answers": {"q0": {"choice": "keep", "confidence": 0.8}}}`
- option→probability dict: `{"questions": {"q0": {"keep": 0.2, "alt0": 0.8}}}`
- list of label/score: `{"results": {"q0": [{"label": "keep", "score": 0.3}, {"label": "alt0", "score": 0.7}]}}`
- chat content: fenced JSON and JSON surrounded by prose garbage.

## STATE_KEY observed

**Live observation: unknown / unverified (no keys).** Fake-HTTP tests observed:

- `state` accepted directly with HTTP 200 and persisted.
- HTTP 400 `"Unknown field: state"` followed by retry with `input` accepted and persisted;
  subsequent requests use `input` first.
- HTTP 400 after retry marks the backend dead for the run.

To obtain real observations on Colab with keys set, run:

```bash
grammophone probe --llm-backend auto
```

Probe prints per backend: HTTP status, STATE_KEY, raw JSON of one sample question, parsed
result, and estimated cost.
