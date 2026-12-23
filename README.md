# Legacy-Data RAG Copilot

**Status: Work in progress — M2 (data and retrieval).**

This project is a retrieval-augmented copilot for legacy materials data: synthetic
fixed-width records that look like COBOL-origin master data, plus procedure documents.
It answers questions with citations or explicitly abstains when the available evidence
is insufficient. M0 established the boundaries and test harness; M1 added the
deterministic dataset, ingest and quarantine; M2 adds embedding cache, retrieval and
agent-facing search tools. The agent, evaluation, and web UI arrive in later milestones.

## What it will do

- Generate a deterministic synthetic dataset of materials and procedure docs.
- Parse, validate, and quarantine raw fixed-width records before loading them.
- Retrieve grounded passages and structured material facts for each question.
- Use a tool-calling agent that cites sources or abstains instead of guessing.
- Gate changes in CI with a 45-question golden evaluation set.
- Offer a small web UI for asking questions and inspecting citations.

Implemented today: dataset generation and `copilot ingest`, document chunking,
embedding cache and `copilot embed`, cosine document search and `copilot search`,
plus read-only SQL and retrieval tools with citations. The `copilot ask` and
`copilot eval` commands are not present yet.

## Architecture

- `copilot.config` — environment and `.env` settings via pydantic-settings,
  including `DATA_DIR` and `DATABASE_PATH`.
- `copilot.llm.client` — retrying client for OpenCode Go chat, embeddings, and
  usage, with a stable `x-opencode-session` header per conversation.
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
- `copilot.api` — FastAPI app with `GET /health` and `GET /materials/{matnr}`.
- `copilot.cli` — `--version`, `ingest [--seed 42]`, `embed`, and
  `search "query" [--k 5]`.

Data flows from the deterministic generator through raw files, parsing and
validation into SQLite, then through the embedding cache and retrieval/SQL tools
for API and agent use. Embeddings are cached by chunk content hash and model;
`ingest` clears them so stale vectors are never reused after a reload.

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
The API app is built with `create_app(settings)`; a long-running server entry point
arrives in a later milestone. Check the installed CLI with:

```bash
uv run copilot --version
```

## Tests

```bash
uv run pytest -m "not live"
```

Live tests are marked `live`, call the real OpenCode Go API, and are skipped when
`OPENCODE_API_KEY` is not set. They are excluded from CI. Retrieval tests use a
deterministic offline fake embedder, so no network calls are made.
