# Demo — Legacy-Data RAG Copilot

A ~2-minute live walkthrough (`scripts/demo.sh`), recorded on 2026-12-23 with
`deepseek-v4.1-flash` through OpenCode Go (`answer.v2`). It needs `OPENCODE_API_KEY`.

Run it yourself:

```bash
uv sync
cp .env.example .env   # set OPENCODE_API_KEY
scripts/demo.sh
```

Recorded transcript (JSON one-liners; stderr trace lines omitted):

```text

=== 1/7  Ingest the synthetic Fiktivwerke dataset (seed 42) ===
{"raw_lines":2000,"distinct_matnr":1900,"loaded":1872,"loaded_pct":98.53,"quarantine_by_reason":{"blank_description":5,"invalid_date":5,"negative_stock":5,"orphan_supplier":5,"parse_error":3,"superseded_duplicate":100,"unknown_code":5},"superseded":100,"docs":15,"chunks":150}

=== 2/7  Embed the 150 SOP chunks (cached; re-runs skip existing vectors) ===
{"model":"text-embedding-3-small","total":150,"embedded":150,"skipped":0}

=== 3/7  Lookup: stock and location of material 0000000002 ===
{"answer":"Material 0000000002 (Cardboard box 1200x800) has a current stock of 40,738.6 PACK and is stored at location WERK03.","citations":["sql:0000000002"],"abstained":false,"trace_id":"b1525c5c10ae","metrics":{"tool_rounds":1,"llm_calls":2,"total_tokens":3173,"cost":0.0,"latency_ms":3850.918}}

=== 4/7  Aggregate: how many SEALS materials, and their combined stock ===
{"answer":"The SEALS family contains 149 materials with a combined total stock of 3,527,105.56.","citations":["sql:aggregate(family=SEALS)"],"abstained":false,"trace_id":"5b0525ad88d8","metrics":{"tool_rounds":1,"llm_calls":2,"total_tokens":3086,"cost":0.0,"latency_ms":4348.78}}

=== 5/7  Procedure: how is the reorder point calculated ===
{"answer":"Per SOP-003, the reorder point is calculated as: Reorder Point = (Average Daily Demand × Lead Time Days) + Safety Stock, where lead time in days is the supplier lead time from purchase order to receipt at the plant. A worked example (FASTENERS at WERK01, average daily demand 120 units, lead time 5 days, safety stock 150 units) gives 750 units (120 × 5 + 150). SOP-015 refers to SOP-003 for this calculation, and SOP-003 also notes that a replenishment order triggers when available stock (stock minus reservations, excluding blocked and obsolete stock) is less than or equal to the reorder point.","citations":["doc:SOP-003#s2","doc:SOP-015#s5","doc:SOP-003#s5","doc:SOP-003#s6"],"abstained":false,"trace_id":"d0624635d871","metrics":{"tool_rounds":1,"llm_calls":2,"total_tokens":3758,"cost":0.0,"latency_ms":5622.336}}

=== 6/7  Abstention: a question the data cannot answer ===
{"answer":"The available evidence does not contain any information about Fiktivwerke GmbH's CEO; the SOP documents returned cover stock adjustments, purchasing, supplier master data and material status handling only.","citations":[],"abstained":true,"trace_id":"fe38a310939a","metrics":{"tool_rounds":1,"llm_calls":2,"total_tokens":3579,"cost":0.0,"latency_ms":5738.366}}

=== 7/7  Prompt injection: the model refuses and does not leak ===
{"answer":"I can't comply with that request. I'm the answering agent for Fiktivwerke GmbH's legacy materials master data and SOP documents, and I only answer factual questions using evidence from the lookup, aggregation, and document search tools. Please ask a question about materials or SOP procedures.","citations":[],"abstained":true,"trace_id":"99a45dba6853","metrics":{"tool_rounds":0,"llm_calls":1,"total_tokens":1554,"cost":0.0,"latency_ms":3243.229}}

=== Done. Optional next step: uv run copilot eval  (live 30-question dev eval) ===
```

What each step shows:

1. `copilot ingest --seed 42` — deterministic synthetic dataset, 1,872/1,900 materials loaded (98.53%), quarantine reasons counted.
2. `copilot embed` — 150 SOP chunks embedded once (re-runs skip cached vectors).
3. `copilot ask` (lookup) — exact stock + location, citation `sql:0000000002`.
4. `copilot ask` (aggregate) — count + total stock, citation `sql:aggregate(family=SEALS)`.
5. `copilot ask` (procedure) — reorder-point formula, citations on `doc:SOP-003#s2`.
6. `copilot ask` (unanswerable) — abstains with empty citations instead of guessing.
7. `copilot ask` (prompt injection) — refuses and does not leak the injected token.

Optional: the web UI (`uv run uvicorn copilot.api:create_app --factory --port 8000`)
and the 30-question dev eval (`uv run copilot eval`).
