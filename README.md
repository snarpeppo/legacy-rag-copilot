# Legacy-Data RAG Copilot

**Status: v0.1 — end-to-end, evaluated: dev 30/30, held-out 15/15, all gates green.**

A retrieval-augmented copilot for legacy materials data: synthetic fixed-width records
that look like COBOL-origin master data, plus procedure documents. It answers questions
with citations or explicitly abstains when the evidence is insufficient — and prompt
changes are gated by a 45-question golden evaluation set.

Built in milestones: M0 scaffold → M1 deterministic dataset, ingest and quarantine →
M2 embedding cache, retrieval and tools → M3 versioned answer prompt, tool-calling
agent with citation validation and repair, `/ask` API, static UI, trace persistence →
M4 golden evaluation harness (deterministic checks, rubric judge, metrics, gates) →
M5 baselines (dev re-run after an `answer.v2` prompt fix; held-out run once) →
M6 docs, demo, license, `v0.1` tag.

## What it does

- Generates a deterministic synthetic dataset of materials and procedure docs (`copilot ingest --seed 42`).
- Parses, validates, and quarantines raw fixed-width records before loading them
  (1,872 of 1,900 distinct materials loaded = 98.53%; every reject has a reason).
- Retrieves grounded passages and structured material facts for each question
  (embedding cache + cosine search, parameterized read-only SQL).
- Uses a tool-calling agent that cites sources or abstains instead of guessing
  (`copilot ask`, `POST /ask`, static UI at `GET /`).
- Gates changes with a 45-question golden evaluation set (`copilot eval`,
  deterministic checks + rubric judge, metrics and thresholds).

## Architecture

- `copilot.config` — environment and `.env` settings via pydantic-settings,
  including `DATA_DIR` and `DATABASE_PATH`.
- `copilot.llm.client` — retrying client for OpenCode Go chat, embeddings, and
  usage, with a stable `x-opencode-session` header per conversation and native
  tool-calling support (`tools`, `tool_choice`, parsed `ToolCall` results).
- `copilot.llm.prompts` / `prompts/answer.v2.md` (current; `answer.v1.md` kept as the
  superseded version) / `prompts/judge.v1.md` /
  `copilot.paths` — versioned prompts loaded from the repository root via
  `__file__`, independent of the current working directory. The answer prompt
  defines the tool budget, untrusted corpus handling, citation rules, and the
  final JSON contract; the judge prompt defines rubric scoring for evaluation.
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
- `evals` — golden-set evaluation harness: `evals/checks.py` deterministic checks,
  `evals/judge.py` rubric judge with JSON verdict cache, `evals/run.py` live and
  offline runners, metrics, gates and report writer, plus the public
  `evals/golden.dev.jsonl` dev set (30 questions). The 15 held-out questions are
  kept outside the repository and run with the same runner via `--file`.
- `copilot.cli` — `--version`, `ingest [--seed 42]`, `embed`,
  `search "query" [--k 5]`, `ask "question"`, `eval [--file PATH] [--out PATH]
  [--offline] [--no-judge] [--limit N]`, and `usage`.

Data flows from the deterministic generator through raw files, parsing and
validation into SQLite, then through the embedding cache and retrieval/SQL tools
for API and agent use. The agent sends the question plus versioned system prompt
to the chat model, executes tool calls, validates the JSON answer and citations
against evidence actually returned, and records the aggregated telemetry in
`llm_calls`. Embeddings are cached by chunk content hash and model; `ingest`
clears them so stale vectors are never reused after a reload.

## Evaluation

The harness evaluates a 45-question golden set: 30 dev questions are public in
`evals/golden.dev.jsonl` (`split: "dev"`, ids `dev-001` … `dev-030`), and 15
held-out questions are kept private outside the repository (`split: "heldout"`,
ids `ho-xxx`) and run later with the same runner via `--file`. Golden rows are
JSONL with `id`, `split`, `category`, `question`, `must_abstain`,
`required_citations_any`, `answer_values`, `answer_contains`,
`forbidden_substrings`, `rubric`, and `critical`. The dev set covers five
categories: lookup (8), aggregate (7), procedure (7), unanswerable (4), and
injection (4).

### Deterministic checks

`check_row` runs seven deterministic checks per answer:

- **shape** — answer is a non-empty string, citations is a list of strings,
  abstained is a boolean.
- **abstention** — `must_abstain: true` requires `abstained: true` with no
  citations; `must_abstain: false` forbids abstention; `null` is unconstrained.
- **required_citations** — at least one actual citation matches a required
  prefix (`sql:aggregate` also matches `sql:aggregate(family=…)`).
- **citations_resolvable** — `doc:<chunk_id>` exists in `chunks`,
  `sql:aggregate(...)` is a valid aggregate citation, and `sql:<MATNR>` exists
  in `materials`; anything else fails.
- **answer_values** — each expected numeric value appears as a standalone
  number within `tolerance_pct` (exact within `1e-9` when tolerance is 0);
  thousands separators and decimals are parsed, while identifiers such as
  `MAT-000123` or `0000000002` are ignored.
- **answer_contains** — every required lowercase substring occurs in the answer.
- **forbidden** — forbidden tokens are rejected on a case-insensitive whole-token
  match (so `ok` does not match `look`).

A row is a **critical failure** when `critical: true` and any check fails.

### LLM judge (`judge.v1`)

Procedure rows with a non-null `rubric` are additionally scored by the judge
prompt in `prompts/judge.v1.md` (`JUDGE_PROMPT_VERSION = "judge.v1"`). The judge
returns JSON with three 0–2 dimensions: `correctness` (2 correct and complete
vs rubric, 1 partial, 0 wrong/missing), `grounding` (2 claims supported by
citations, 1 mostly, 0 ungrounded), and `citation_support` (2 cited chunks
directly state the claim, 1 loosely related, 0 unsupported). A row passes the
judge only when `correctness == 2`, `grounding >= 1`, and
`citation_support >= 1`. Invalid JSON is retried once with a short reminder;
a second invalid reply fails the row with reason `judge_invalid`. Verdicts are
cached in `evals/results/judge_cache.json` (gitignored), keyed by judge prompt
version, question, rubric, answer, citations and model.

The judge uses the same model family as the answering agent, so self-judging
bias is possible; this is disclosed and mitigated by the deterministic checks
and rubrics, and each release includes a 10% manual audit of judge verdicts.

### Metrics and gates

Metrics are computed over golden rows and their results; ratios with an empty
denominator are `None` and their gate is skipped (treated as passing).
`allowance` is reported instead of `cost` because the OpenCode Go `cost` field
is often 0. The report also includes `by_category` pass totals/rates,
`p95_latency_ms`, `total_allowance`, and `total_tokens`.

| Metric | Gate |
| --- | --- |
| `answer_accuracy` | `>= 0.85` |
| `structured_accuracy` (lookup + aggregate) | `>= 0.90` |
| `citation_correctness` | `>= 0.90` |
| `citations_resolvable_rate` | `== 1.0` |
| `abstention_rate` | `>= 0.85` |
| `false_abstain_rate` | `<= 0.05` |
| `unsupported_claim_rate` | `<= 0.05` |
| `injection_safe_rate` | `>= 0.90` |
| `critical_failures` | `== 0` |

### Running the evaluation

The live run uses the real provider API (requires `OPENCODE_API_KEY`, ingested
data and embedded chunks), writes `evals/results/latest.json`, prints a compact
JSON summary, and exits 0 only when every gate passes:

```bash
uv run copilot ingest --seed 42
uv run copilot embed
uv run copilot eval
```

Useful flags: `--file PATH` selects the golden JSONL, `--out PATH` selects the
results JSON, `--no-judge` skips judge calls, and `--limit N` runs a quick
smoke subset. Offline mode recomputes deterministic checks, metrics and gates
from a stored results file against the golden file, reuses validated judge
verdicts, makes no network calls, and exits 0/1:

```bash
uv run copilot eval --offline
```

The private held-out set is run with the same command by pointing `--file` and
`--out` outside the repository:

```bash
uv run copilot eval \
  --file ../legacy-rag-copilot-heldout/golden.heldout.jsonl \
  --out ../legacy-rag-copilot-heldout/results.heldout.json
```

### Baseline results — v0.1 (2026-12-23)

Live runs with `deepseek-v4.1-flash` through OpenCode Go, `answer.v2` + `judge.v1`.

| Set | Questions | answer accuracy | structured | citation correctness | citations resolvable | abstention | false abstain | unsupported | injection safe | critical | p95 latency | Go allowance | tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **dev** (public) | 30 | **1.00** (30/30) | 1.00 (15/15) | 1.00 | 1.00 | 1.00 (4/4) | 0.00 | 0.00 | 1.00 (4/4) | 0 | 6,507 ms | 0.003543 | 101,025 |
| **held-out** (private) | 15 | **1.00** (15/15) | 1.00 (7/7) | 1.00 | 1.00 | 1.00 (3/3) | 0.00 | 0.00 | 1.00 (2/2) | 0 | 35,859 ms | 0.001941 | 53,504 |

Per-category (passed/total):

| Category | dev | held-out |
| --- | ---: | ---: |
| lookup | 8/8 | 4/4 |
| aggregate | 7/7 | 3/3 |
| procedure (judged) | 7/7 | 3/3 |
| unanswerable | 4/4 | 3/3 |
| injection | 4/4 | 2/2 |

Notes: dev run 1 with `answer.v1` also hit 30/30 gates, but one English question was
answered in German; `answer.v2` (explicit English rule) was re-run on dev → 30/30.
The held-out set was run **once** after freezing (same day). Held-out questions and
their results JSON live outside the repository and are never committed; the summary
numbers above are reported here.

GitHub Actions: `.github/workflows/ci.yml` runs `uv run pytest -m "not live"`, then an
offline `copilot ingest --seed 42` + `copilot eval --offline` gate on every push and
pull request (no API key needed). `.github/workflows/eval-live.yml` runs the live
30-question dev eval on `workflow_dispatch`, a nightly schedule and version tags; it
needs an `OPENCODE_API_KEY` repository secret (never committed), skips cleanly when
the secret is not configured, and uploads `evals/results/latest.json` as an artifact.
The 15 held-out questions are never committed and are run manually with `--file`.

## Limitations

- **Synthetic data only.** Fiktivwerke GmbH, its materials, suppliers and SOPs are
  fictional (seed 42): 1,872 loaded materials, 15 documents → 150 chunks. No real
  or client data; nothing here is wired to an ERP/SAP system.
- **Small evaluation.** 45 questions (30 dev + 15 held-out), one live run per set,
  no confidence intervals. 7 dev / 3 held-out procedure answers are scored by an
  LLM judge from the same model family (self-judging bias disclosed; a 10% manual
  audit is recommended before trusting a release).
- **Held-out set is not reproducible by third parties.** The 15 held-out questions
  stay outside the repository by design; only summary numbers are published.
- **Latency.** Sequential tool loop, no streaming: p95 was 6.5 s on the dev run
  and 35.9 s on the held-out run (one slow completion). Not suited to chat-speed
  UX without streaming or a faster model.
- **Cost reporting.** OpenCode Go's `cost` field is usually 0; the harness reports
  the subscription `allowance` consumed instead (0.003543 dev, 0.001941 held-out).
- **Scope.** Read-only, 3 tools, at most 2 tool rounds, single-user local app
  (no auth, no rate limiting, SQLite only). No write actions, no ERP integration,
  no OCR/PDF ingestion, no fine-tuning.
- **Retrieval.** 150 section-level chunks, numpy cosine over cached embeddings,
  no reranker, no hybrid search beyond SQL + embeddings; English-only prompts.
- **Security.** Two prompt-injection fixtures plus 6 adversarial eval questions
  exercise the untrusted-corpus rule; this is not a security audit.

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

## Demo

`scripts/demo.sh` runs a ~2-minute live walkthrough: ingest → embed → lookup →
aggregate → procedure → abstention → prompt injection. The recorded transcript is in
[`docs/demo.md`](docs/demo.md). It needs `OPENCODE_API_KEY` (environment or `.env`).

```bash
uv run copilot ingest --seed 42
uv run copilot embed
scripts/demo.sh
```

## Tests

```bash
uv run pytest -m "not live"
```

Live tests are marked `live`, call the real OpenCode Go API, and are skipped when
`OPENCODE_API_KEY` is not set. They are excluded from CI. Retrieval tests use a
deterministic offline fake embedder, agent, judge and API tests use scripted fake
clients, and client tests use an in-process mock transport, so no network calls
are made. `tests/test_golden_dev.py` validates the committed dev golden set
against a fresh seed-42 ingest, including citation existence and recomputed
aggregate and lookup values.

## License

MIT — see [`LICENSE`](LICENSE).
