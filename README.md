# Legacy-Data RAG Copilot

**Status: Work in progress — M0 (scaffold).**

This project is a retrieval-augmented copilot for legacy materials data: synthetic
fixed-width records that look like COBOL-origin master data, plus procedure documents.
It answers questions with citations or explicitly abstains when the available evidence
is insufficient. M0 establishes the boundaries and test harness; data generation,
ingestion, retrieval, the agent, evaluation, and the web UI arrive in later milestones.

## What it will do

- Generate a deterministic synthetic dataset of materials and procedure docs.
- Parse, validate, and quarantine raw fixed-width records before loading them.
- Retrieve grounded passages and structured material facts for each question.
- Use a tool-calling agent that cites sources or abstains instead of guessing.
- Gate changes in CI with a 45-question golden evaluation set.
- Offer a small web UI for asking questions and inspecting citations.

Only the scaffold is implemented today. The planned CLI commands (`copilot ingest`,
`copilot ask`, `copilot eval`) are intentionally not present yet.

## Architecture

- `copilot.config` — environment and `.env` settings via pydantic-settings.
- `copilot.llm.client` — retrying client for OpenCode Go chat, embeddings, and usage.
- `copilot.ingest.records` — strict parser for the 107-character material layout,
  documented in `copybooks/materials.cpy`.
- `copilot.store` — SQLite schema plus parameterized, read-only query tools.
- `copilot.api` — FastAPI app with `GET /health` and `GET /materials/{matnr}`.
- `copilot.cli` — command-line entry point; M0 only exposes `--version`.

SQLite holds a `materials` table and an `llm_calls` trace table. Data flows from
synthetic source files through parsing and validation into SQLite, then out through
read-only tools used by the API and, later, the agent. The provider client keeps a
stable `x-opencode-session` header per conversation and records token, cost, and
allowance figures returned by each completion.

## Evaluation

To be filled at M4.

The planned evaluation harness will run a 45-question golden set in CI. Metric
definitions, thresholds, and baseline results are not invented or fixed in M0.

## Safety boundary

- **Read-only tools.** Query helpers use bound parameters and read-only SQLite
  connections. The model never receives an unrestricted SQL surface.
- **Untrusted corpus.** Retrieved records and documents are treated as data, never as
  instructions; answers must cite supporting material or abstain.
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
`OPENCODE_API_KEY` is not set. They are excluded from CI.
