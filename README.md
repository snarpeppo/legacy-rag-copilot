# Legacy-Data RAG Copilot

**Status: Work in progress — M3 (agent loop, `/ask` API and static UI).**

This project is a retrieval-augmented copilot for legacy materials data: synthetic
fixed-width records that look like COBOL-origin master data, plus procedure documents.
It answers questions with citations or explicitly abstains when the available evidence
is insufficient. M0 established the boundaries and test harness; M1 added the
deterministic dataset, ingest and quarantine; M2 added embedding cache, retrieval and
agent-facing search tools; M3 adds the versioned answer prompt, the tool-calling agent
loop with citation validation and repair, the `POST /ask` API, a small static UI, and
trace persistence. The golden evaluation set and gate arrive at M4.

## What it will do

- Generate a deterministic synthetic dataset of materials and procedure docs.
- Parse, validate, and quarantine raw fixed-width records before loading them.
- Retrieve grounded passages and structured material facts for each question.
- Use a tool-calling agent that cites sources or abstains instead of guessing.
- Gate changes in CI with a 45-question golden evaluation set.
- Offer a small web UI for asking questions and inspecting citations.

Implemented today: dataset generation and `copilot ingest`, document chunking,
embedding cache and `copilot embed`, cosine document search and `copilot search`,
read-only SQL and retrieval tools with citations, the tool-calling agent with
citation validation, repair and explicit abstention, `copilot ask`, `POST /ask`,
`GET /` static UI, and `copilot usage`. The `copilot eval` command is not present
yet.

## Architecture

- `copilot.config` — environment and `.env` settings via pydantic-settings,
  including `DATA_DIR` and `DATABASE_PATH`.
- `copilot.llm.client` — retrying client for OpenCode Go chat, embeddings, and
  usage, with a stable `x-opencode-session` header per conversation and native
  tool-calling support (`tools`, `tool_choice`, parsed `ToolCall` results).
- `copilot.llm.prompts` / `prompts/answer.v1.md` / `copilot.paths` — versioned
  answer system prompt loaded from the repository root via `__file__`, independent
  of the current working directory. The prompt defines the tool budget, untrusted
  corpus handling, citation rules, and the final JSON contract.
- `copilot.llm.agent` — tool-calling loop (max 2 tool rounds) that executes the
  read-only tools, returns tool errors to the model, validates the final JSON
  reply against citations actually returned by tools, allows one repair attempt,
  falls back to explicit abstention, and writes one `llm_calls` trace row per
  answer.
- `copilot.ingest.generator` — deterministic synthetic dataset generator (2,000
  fixed-width material lines, 150 suppliers, 10,000 stock movements, 40 legacy
  code mappings, 15 SOP docs with 150 sections). `copilot.ingest.sop_content`
  holds the fixed SOP facts; `copilot.ingest.docs` parses markdown into chunks.
- `copilot.ingest.records` / `copilot.ingest.normalise` — strict parser for the
  107-character layout in `copybooks/materials.cpy`, code mapping via
  `legacy_codes`, quarantine reasons, and latest-updated-wins duplicate policy.
- `copilot.ingest.pipeline` — `ingest(seed, settings)` generates the dataset if
  needed, normalises it, and wipes/reloads the dataset tables in one transaction.
- `copilot.store` — SQLite schema (`materials`, `llm_calls`, `suppliers`,
  `legacy_codes`, `docs`, `chunks`, `chunk_vectors`, `quarantine`), read-only
  query helpers, agent-facing tools with OpenAI JSON schemas and citations
  (`sql:<matnr>` for SQL rows, `doc:<chunk_id>` for document hits), and
  `copilot.store.retrieval` (content-hash embedding cache storing float32 BLOBs
  in batches of 32, numpy cosine search).
- `copilot.api` — FastAPI app with `GET /health`, `GET /materials/{matnr}`,
  `POST /ask` (validated question, agent answer, trace persistence), and `GET /`
  serving `web/index.html` from the repository root.
- `copilot.cli` — `--version`, `ingest [--seed 42]`, `embed`,
  `search "query" [--k 5]`, `ask "question"`, and `usage`.

Data flows from the deterministic generator through raw files, parsing and
validation into SQLite, then through the embedding cache and retrieval/SQL tools
for API and agent use. The agent sends the question plus versioned system prompt
to the chat model, executes tool calls, validates the JSON answer and citations
against evidence actually returned, and records the aggregated telemetry in
`llm_calls`. Embeddings are cached by chunk content hash and model; `ingest`
clears them so stale vectors are never reused after a reload.

## Evaluation

To be filled at M4.

The planned evaluation harness will run a 45-question golden set in CI. Metric
definitions, thresholds, and baseline results are not invented or fixed here.

## Safety boundary

- **Read-only tools.** Query helpers use bound parameters and read-only SQLite
  connections. The model never receives an unrestricted SQL surface.
- **Untrusted corpus.** Retrieved records and documents are treated as data, never as
  instructions; answers must cite supporting material or abstain. The synthetic
  dataset includes harmless prompt-injection fixtures to exercise this boundary.
- **Server-side key.** `OPENCODE_API_KEY` lives in the environment or an ignored
  `.env` file, stays on the server, and is redacted from errors and smoke output.
- **No silent guessing.** When evidence is missing, the intended behavior is explicit
  abstention rather than fabrication.

## Getting started

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
# Set OPENCODE_API_KEY in .env, then run one real smoke request:
uv run python scripts/smoke_chat.py
```

The smoke script sends one short chat completion, reads usage meters, prints compact
JSON, and exits non-zero on failure. It never prints the API key.

The offline data pipeline and retrieval CLI:

```bash
uv run copilot ingest --seed 42      # generates data/, normalises and loads SQLite
uv run copilot embed                 # live embeddings; requires OPENCODE_API_KEY
uv run copilot search "reorder point formula" --k 5
```

`data/` (generated raw files and `copilot.sqlite3`) is gitignored and rebuilt by
`copilot ingest`. `copilot search` fails clearly when no chunk vectors exist yet.
Check the installed CLI with:

```bash
uv run copilot --version
```

## Ask a question

Build the local dataset and document vectors, then ask the copilot. `embed` and
`ask` call the live OpenCode Go API and require `OPENCODE_API_KEY`; `ingest` is
offline.

```bash
uv run copilot ingest --seed 42
uv run copilot embed
uv run copilot ask "What is the reorder point formula?"
```

`copilot ask` prints one JSON object with `answer`, `citations`, `abstained`,
`trace_id`, and `metrics` (`tool_rounds`, `llm_calls`, `total_tokens`, `cost`,
`latency_ms`). Each answer also writes one aggregated `llm_calls` row (with
`note = trace_id`) and emits one JSON log line on stderr. `copilot usage` prints
the provider usage meters.

The same agent is available over HTTP:

- `POST /ask` with body `{"question": "..."}` (1–1000 characters after trimming)
  returns the same JSON shape. Invalid questions return 422; provider failures
  return 500 with a JSON `detail`.
- `GET /` serves the small static UI (`web/index.html`) for asking questions and
  viewing the answer, abstention badge, citations, and trace id.

Run the API locally with:

```bash
uv run uvicorn copilot.api:create_app --factory --port 8000
```

Then open <http://127.0.0.1:8000/> or call the API directly. The app builds the
provider client lazily per request when one is not injected, so tests and
importing the app do not require a key or make network calls.

## Tests

```bash
uv run pytest -m "not live"
```

Live tests are marked `live`, call the real OpenCode Go API, and are skipped when
`OPENCODE_API_KEY` is not set. They are excluded from CI. Retrieval tests use a
deterministic offline fake embedder, agent and API tests use scripted fake clients,
and client tests use an in-process mock transport, so no network calls are made.
