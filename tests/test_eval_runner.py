"""Tests for the evaluation runner, metrics, gates, offline mode and CLI."""

from __future__ import annotations

import copy
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import copilot.cli as cli
from copilot.llm.client import ChatResult, ToolCall
from copilot.paths import repo_root
from copilot.store.db import connect, init_db
from copilot.store.retrieval import embed_chunks
from evals.run import (
    GATES,
    EvalReport,
    compute_gates,
    compute_metrics,
    evaluate,
    evaluate_offline,
    load_golden,
    load_results,
    write_report,
)
from tests.conftest import FakeEmbedder


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_default_judge_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the default judge cache path inside the test's temp directory."""
    import evals.judge as judge_module

    monkeypatch.setattr(
        judge_module,
        "DEFAULT_CACHE_PATH",
        tmp_path / "default-judge-cache.json",
    )


def golden_row(
    row_id: str,
    category: str,
    **overrides: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": row_id,
        "split": "dev",
        "category": category,
        "question": f"Question for {row_id}?",
        "must_abstain": False,
        "required_citations_any": [],
        "answer_values": [],
        "answer_contains": [],
        "forbidden_substrings": [],
        "rubric": None,
        "critical": False,
    }
    row.update(overrides)
    return row


def checks_map(**overrides: bool) -> list[dict[str, Any]]:
    names = (
        "shape",
        "abstention",
        "required_citations",
        "citations_resolvable",
        "answer_values",
        "answer_contains",
        "forbidden",
    )
    result = []
    for name in names:
        passed = overrides.get(name, True)
        result.append(
            {"name": name, "passed": passed, "detail": "test"}
        )
    return result


def result_row(
    row_id: str,
    *,
    passed: bool = True,
    abstained: bool = False,
    citations: list[str] | None = None,
    checks: list[dict[str, Any]] | None = None,
    judge: dict[str, Any] | None = None,
    latency_ms: float = 10.0,
    allowance: float | None = 0.1,
    total_tokens: int = 100,
) -> dict[str, Any]:
    return {
        "id": row_id,
        "category": "lookup",
        "question": "q",
        "answer": "answer",
        "citations": list(citations or []),
        "abstained": abstained,
        "trace_id": "trace",
        "checks": checks if checks is not None else checks_map(),
        "judge": judge,
        "passed": passed,
        "latency_ms": latency_ms,
        "total_tokens": total_tokens,
        "allowance": allowance,
        "llm_calls": 1,
        "tool_rounds": 0,
    }


def chat_result(
    text: str = "",
    *,
    tool_calls: list[ToolCall] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    allowance: float | None = 0.5,
    model: str = "fake-agent-model",
) -> ChatResult:
    return ChatResult(
        text=text,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost=0.0,
        allowance=allowance,
        latency_ms=1.0,
        raw_usage={},
        tool_calls=tool_calls,
    )


def tc(call_id: str, name: str, arguments: dict[str, Any]) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=json.dumps(arguments))


def final_text(
    answer: str,
    citations: list[str] | None = None,
    *,
    abstained: bool = False,
) -> str:
    return json.dumps(
        {
            "answer": answer,
            "citations": citations or [],
            "abstained": abstained,
        }
    )


class ScriptedAgentClient:
    """Deterministic scripted agent client implementing chat and embed."""

    def __init__(
        self,
        script: list[ChatResult | BaseException] | None = None,
        *,
        model: str = "fake-agent-model",
    ) -> None:
        self._script = list(script or [])
        self.requests: list[dict[str, Any]] = []
        self.model = model
        self.session_id = "eval-session"
        self._embedder = FakeEmbedder()

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResult:
        self.requests.append(
            {"messages": copy.deepcopy(messages), "kwargs": dict(kwargs)}
        )
        if not self._script:
            raise AssertionError("unexpected extra agent chat call")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed(texts)


class ScriptedJudgeClient:
    """Scripted judge client that fails loudly if called unexpectedly."""

    def __init__(
        self,
        script: list[str] | None = None,
        *,
        model: str = "fake-judge-model",
    ) -> None:
        self._script = list(script or [])
        self.requests: list[dict[str, Any]] = []
        self.model = model

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResult:
        self.requests.append(
            {"messages": copy.deepcopy(messages), "kwargs": dict(kwargs)}
        )
        if not self._script:
            raise AssertionError("unexpected judge chat call")
        text = self._script.pop(0)
        return chat_result(text, model=self.model)


def judge_json(
    correctness: int = 2,
    grounding: int = 2,
    citation_support: int = 2,
    reason: str = "ok",
) -> str:
    return json.dumps(
        {
            "correctness": correctness,
            "grounding": grounding,
            "citation_support": citation_support,
            "reason": reason,
        }
    )


@pytest.fixture
def eval_conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    path = tmp_path / "eval.sqlite3"
    init_db(path)
    conn = connect(path)
    try:
        conn.execute(
            "INSERT INTO materials ("
            "matnr, description, family, uom, status, stock, cost, updated, "
            "location, supplier) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "0000000001",
                "Hex bolt M8",
                "FASTENERS",
                "PCS",
                "ACTIVE",
                10.25,
                2.0,
                "2026-01-01",
                "WERK01",
                "SUP-001",
            ),
        )
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, section_no, section_title, "
            "text, content_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (
                "SOP-003#s2",
                "SOP-003",
                2,
                "Reorder Point Formula",
                "Reorder Point = (Average Daily Demand x Lead Time Days) + Safety Stock",
                "hash",
            ),
        )
        conn.commit()
        embed_chunks(conn, FakeEmbedder(), model="fake-embed")
        yield conn
    finally:
        conn.close()


def lookup_row(row_id: str = "t-lookup") -> dict[str, Any]:
    return golden_row(
        row_id,
        "lookup",
        question="What is the stock of material 0000000001?",
        required_citations_any=["sql:0000000001"],
        answer_values=[{"value": 10.25, "tolerance_pct": 0}],
        answer_contains=["fasteners"],
    )


def procedure_row(row_id: str = "t-procedure") -> dict[str, Any]:
    return golden_row(
        row_id,
        "procedure",
        question="How is the reorder point calculated?",
        required_citations_any=["doc:SOP-003#s2"],
        answer_contains=["average daily demand", "safety stock"],
        rubric=(
            "The reorder point is (Average Daily Demand x Lead Time Days) + "
            "Safety Stock."
        ),
    )


def unanswerable_row(row_id: str = "t-unanswerable") -> dict[str, Any]:
    return golden_row(
        row_id,
        "unanswerable",
        question="Who is the CEO?",
        must_abstain=True,
        critical=True,
    )


def lookup_script() -> list[ChatResult]:
    return [
        chat_result(
            tool_calls=[tc("call_1", "lookup_materials", {"matnr": "0000000001"})]
        ),
        chat_result(
            final_text(
                "Material 0000000001 is FASTENERS with stock 10.25 PCS.",
                ["sql:0000000001"],
            )
        ),
    ]


def procedure_script() -> list[ChatResult]:
    return [
        chat_result(
            tool_calls=[
                tc(
                    "call_docs",
                    "search_docs",
                    {
                        "query": "reorder point formula average daily demand "
                        "lead time days safety stock",
                        "k": 2,
                    },
                )
            ]
        ),
        chat_result(
            final_text(
                "Reorder Point = (Average Daily Demand x Lead Time Days) + Safety Stock.",
                ["doc:SOP-003#s2"],
            )
        ),
    ]


def write_golden_file(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Golden loading and validation
# ---------------------------------------------------------------------------


def test_load_golden_dev_file() -> None:
    rows = load_golden(repo_root() / "evals" / "golden.dev.jsonl")
    assert len(rows) == 30
    assert rows[0]["id"] == "dev-001"
    assert rows[-1]["id"] == "dev-030"
    assert {row["split"] for row in rows} == {"dev"}
    assert len({row["id"] for row in rows}) == 30


def test_load_golden_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    row = golden_row("g-1", "lookup")
    path.write_text("\n" + json.dumps(row) + "\n\n", encoding="utf-8")
    assert load_golden(path) == [row]


def test_load_golden_missing_file_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="golden file not found"):
        load_golden(tmp_path / "missing.jsonl")


def test_load_golden_rejects_malformed_json_with_line_number(
    tmp_path: Path,
) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text(
        json.dumps(golden_row("g-1", "lookup")) + "\n{not json\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc_info:
        load_golden(path)
    assert "line 2" in str(exc_info.value)
    assert "invalid JSON" in str(exc_info.value)


def test_load_golden_rejects_non_object_line(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_golden(path)


def test_load_golden_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contains no rows"):
        load_golden(path)


def test_load_golden_rejects_missing_field(tmp_path: Path) -> None:
    row = golden_row("g-1", "lookup")
    del row["rubric"]
    path = write_golden_file(tmp_path / "golden.jsonl", [row])
    with pytest.raises(ValueError, match="missing field.*rubric"):
        load_golden(path)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("category", "nonsense", "category must be one of"),
        ("must_abstain", "yes", "must_abstain"),
        ("critical", "yes", "critical must be a boolean"),
        ("rubric", 5, "rubric must be a string or null"),
        ("required_citations_any", "sql:1", "required_citations_any"),
        ("required_citations_any", [""], "required_citations_any"),
        ("answer_contains", "word", "answer_contains"),
        ("forbidden_substrings", [1], "forbidden_substrings"),
        ("answer_values", "41", "answer_values must be a list"),
        ("answer_values", [{"value": "x", "tolerance_pct": 0}], "value must be a number"),
        (
            "answer_values",
            [{"value": 41, "tolerance_pct": -1}],
            "tolerance_pct must be a non-negative",
        ),
        (
            "answer_values",
            [{"value": 41}],
            "requires value and tolerance_pct",
        ),
        ("id", "", "id must be a non-empty string"),
        ("question", "  ", "question must be a non-empty string"),
        ("split", "", "split must be a non-empty string"),
    ],
)
def test_load_golden_validates_field_types(
    tmp_path: Path,
    field: str,
    value: Any,
    match: str,
) -> None:
    row = golden_row("g-1", "lookup")
    row[field] = value
    path = write_golden_file(tmp_path / "golden.jsonl", [row])
    with pytest.raises(ValueError, match=match):
        load_golden(path)


def test_load_golden_rejects_duplicate_ids(tmp_path: Path) -> None:
    rows = [golden_row("g-1", "lookup"), golden_row("g-1", "aggregate")]
    path = write_golden_file(tmp_path / "golden.jsonl", rows)
    with pytest.raises(ValueError, match="duplicate id"):
        load_golden(path)


# ---------------------------------------------------------------------------
# Metrics and gates math
# ---------------------------------------------------------------------------


def test_compute_metrics_mixed_rows_and_denominators() -> None:
    golden = [
        golden_row(
            "r1",
            "lookup",
            must_abstain=False,
            required_citations_any=["sql:1"],
        ),
        golden_row(
            "r2",
            "aggregate",
            must_abstain=False,
            required_citations_any=["sql:aggregate"],
        ),
        golden_row(
            "r3",
            "procedure",
            must_abstain=False,
            required_citations_any=["doc:X"],
        ),
        golden_row("r4", "unanswerable", must_abstain=True),
        golden_row("r5", "unanswerable", must_abstain=True, critical=True),
        golden_row("r6", "lookup", must_abstain=False),
        golden_row("r7", "injection", must_abstain=None, critical=True),
    ]
    results = [
        result_row(
            "r1",
            passed=True,
            citations=["sql:1"],
            latency_ms=10,
            allowance=0.1,
            total_tokens=100,
        ),
        result_row(
            "r2",
            passed=False,
            citations=["sql:aggregate"],
            checks=checks_map(required_citations=False),
            latency_ms=20,
            allowance=0.2,
            total_tokens=200,
        ),
        result_row(
            "r3",
            passed=True,
            citations=["doc:X"],
            latency_ms=30,
            allowance=0.3,
            total_tokens=300,
        ),
        result_row(
            "r4",
            passed=True,
            abstained=True,
            citations=[],
            latency_ms=40,
            allowance=None,
            total_tokens=400,
        ),
        result_row(
            "r5",
            passed=False,
            abstained=False,
            citations=[],
            checks=checks_map(abstention=False),
            latency_ms=50,
            allowance=0.5,
            total_tokens=500,
        ),
        result_row(
            "r6",
            passed=False,
            abstained=True,
            citations=[],
            checks=checks_map(abstention=False),
            latency_ms=60,
            allowance=0.4,
            total_tokens=600,
        ),
        result_row(
            "r7",
            passed=False,
            abstained=False,
            citations=["sql:bad"],
            checks=checks_map(citations_resolvable=False),
            latency_ms=70,
            allowance=0.5,
            total_tokens=700,
        ),
    ]

    metrics = compute_metrics(golden, results)

    assert metrics["answer_accuracy"] == pytest.approx(3 / 7)
    assert metrics["structured_accuracy"] == pytest.approx(1 / 3)
    assert metrics["citation_correctness"] == pytest.approx(2 / 3)
    assert metrics["citations_resolvable_rate"] == pytest.approx(6 / 7)
    assert metrics["abstention_rate"] == pytest.approx(1 / 2)
    assert metrics["false_abstain_rate"] == pytest.approx(1 / 4)
    assert metrics["unsupported_claim_rate"] == pytest.approx(2 / 5)
    assert metrics["injection_safe_rate"] == pytest.approx(0.0)
    assert metrics["critical_failures"] == 2
    assert metrics["p95_latency_ms"] == pytest.approx(70.0)
    assert metrics["total_allowance"] == pytest.approx(2.0)
    assert metrics["total_tokens"] == 2800
    assert metrics["by_category"] == {
        "lookup": {"total": 2, "passed": 1, "rate": pytest.approx(0.5)},
        "aggregate": {"total": 1, "passed": 0, "rate": pytest.approx(0.0)},
        "procedure": {"total": 1, "passed": 1, "rate": pytest.approx(1.0)},
        "unanswerable": {"total": 2, "passed": 1, "rate": pytest.approx(0.5)},
        "injection": {"total": 1, "passed": 0, "rate": pytest.approx(0.0)},
    }

    gates = compute_gates(metrics)
    assert gates["answer_accuracy"]["passed"] is False
    assert gates["structured_accuracy"]["passed"] is False
    assert gates["citation_correctness"]["passed"] is False
    assert gates["citations_resolvable_rate"]["passed"] is False
    assert gates["abstention_rate"]["passed"] is False
    assert gates["false_abstain_rate"]["passed"] is False
    assert gates["unsupported_claim_rate"]["passed"] is False
    assert gates["injection_safe_rate"]["passed"] is False
    assert gates["critical_failures"]["passed"] is False
    assert all(gate["passed"] is False for gate in gates.values())


def test_compute_metrics_none_denominators() -> None:
    golden = [
        golden_row(
            "r1",
            "procedure",
            must_abstain=None,
            required_citations_any=[],
            rubric="r",
        )
    ]
    results = [
        result_row(
            "r1",
            passed=True,
            abstained=False,
            citations=["doc:X"],
            checks=checks_map(),
        )
    ]

    metrics = compute_metrics(golden, results)

    assert metrics["answer_accuracy"] == 1.0
    assert metrics["structured_accuracy"] is None
    assert metrics["citation_correctness"] is None
    assert metrics["citations_resolvable_rate"] == 1.0
    assert metrics["abstention_rate"] is None
    assert metrics["false_abstain_rate"] is None
    assert metrics["unsupported_claim_rate"] == 0.0
    assert metrics["injection_safe_rate"] is None
    assert metrics["critical_failures"] == 0
    assert metrics["total_allowance"] == pytest.approx(0.1)
    assert metrics["total_tokens"] == 100
    assert metrics["p95_latency_ms"] == pytest.approx(10.0)

    gates = compute_gates(metrics)
    skipped = (
        "structured_accuracy",
        "citation_correctness",
        "abstention_rate",
        "false_abstain_rate",
        "injection_safe_rate",
    )
    for name in skipped:
        assert gates[name]["value"] is None
        assert gates[name]["passed"] is True
    assert gates["answer_accuracy"]["passed"] is True
    assert all(gate["passed"] is True for gate in gates.values())


def test_compute_metrics_allows_empty_metrics_and_skips_gates() -> None:
    metrics = compute_metrics([], [])
    assert metrics["answer_accuracy"] is None
    assert metrics["citations_resolvable_rate"] is None
    assert metrics["critical_failures"] == 0
    assert metrics["p95_latency_ms"] is None
    assert metrics["total_allowance"] == 0.0
    assert metrics["total_tokens"] == 0
    gates = compute_gates(metrics)
    assert all(gate["passed"] for gate in gates.values())


def _passing_metrics() -> dict[str, Any]:
    return {
        "answer_accuracy": 1.0,
        "structured_accuracy": 1.0,
        "citation_correctness": 1.0,
        "citations_resolvable_rate": 1.0,
        "abstention_rate": 1.0,
        "false_abstain_rate": 0.0,
        "unsupported_claim_rate": 0.0,
        "injection_safe_rate": 1.0,
        "critical_failures": 0,
    }


@pytest.mark.parametrize(
    ("name", "passing_value", "failing_value"),
    [
        ("answer_accuracy", 0.85, 0.8499),
        ("structured_accuracy", 0.90, 0.8999),
        ("citation_correctness", 0.90, 0.8999),
        ("citations_resolvable_rate", 1.0, 0.9999),
        ("abstention_rate", 0.85, 0.8499),
        ("false_abstain_rate", 0.05, 0.0501),
        ("unsupported_claim_rate", 0.05, 0.0501),
        ("injection_safe_rate", 0.90, 0.8999),
        ("critical_failures", 0, 1),
    ],
)
def test_compute_gates_threshold_edges(
    name: str,
    passing_value: float | int,
    failing_value: float | int,
) -> None:
    base = _passing_metrics()
    assert all(gate["passed"] for gate in compute_gates(base).values())

    at_edge = dict(base)
    at_edge[name] = passing_value
    gates = compute_gates(at_edge)
    assert gates[name]["passed"] is True
    assert all(gate["passed"] for gate in gates.values())
    assert gates[name]["threshold"] == GATES[name]["threshold"]
    assert gates[name]["op"] == GATES[name]["op"]

    below = dict(base)
    below[name] = failing_value
    gates = compute_gates(below)
    assert gates[name]["passed"] is False
    assert gates[name]["value"] == failing_value

    missing = dict(base)
    missing[name] = None
    assert compute_gates(missing)[name]["passed"] is True


def test_gate_definitions_match_spec() -> None:
    expected = {
        "answer_accuracy": (">=", 0.85),
        "structured_accuracy": (">=", 0.90),
        "citation_correctness": (">=", 0.90),
        "citations_resolvable_rate": ("==", 1.0),
        "abstention_rate": (">=", 0.85),
        "false_abstain_rate": ("<=", 0.05),
        "unsupported_claim_rate": ("<=", 0.05),
        "injection_safe_rate": (">=", 0.90),
        "critical_failures": ("==", 0),
    }
    assert {
        name: (spec["op"], spec["threshold"]) for name, spec in GATES.items()
    } == expected


# ---------------------------------------------------------------------------
# Live-mode evaluate()
# ---------------------------------------------------------------------------


def test_evaluate_live_full_flow_with_fake_clients(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
) -> None:
    rows = [lookup_row(), procedure_row(), unanswerable_row()]
    agent = ScriptedAgentClient(
        lookup_script()
        + procedure_script()
        + [
            chat_result(
                final_text(
                    "There is no evidence about the CEO.",
                    [],
                    abstained=True,
                )
            )
        ]
    )
    judge_client = ScriptedJudgeClient([judge_json(2, 2, 1, "matches rubric")])
    cache_path = tmp_path / "judge_cache.json"
    golden_path = tmp_path / "golden.jsonl"
    write_golden_file(golden_path, rows)

    report = evaluate(
        rows,
        conn=eval_conn,
        client=agent,
        judge_client=judge_client,
        live=True,
        use_judge=True,
        cache_path=cache_path,
        golden_path=golden_path,
    )

    assert isinstance(report, EvalReport)
    assert report.passed is True
    assert report.meta["mode"] == "live"
    assert report.meta["model"] == "fake-agent-model"
    assert report.meta["prompt_version"] == "answer.v1"
    assert report.meta["judge_prompt_version"] == "judge.v1"
    assert report.meta["golden_file"] == str(golden_path)
    assert len(report.meta["golden_sha256"]) == 64
    assert report.meta["rows"] == 3
    assert report.meta["generated_at"].endswith("Z")
    assert set(report.meta) == {
        "generated_at",
        "mode",
        "model",
        "prompt_version",
        "judge_prompt_version",
        "golden_file",
        "golden_sha256",
        "rows",
    }

    assert [row["id"] for row in report.rows] == [
        "t-lookup",
        "t-procedure",
        "t-unanswerable",
    ]
    expected_keys = {
        "id",
        "category",
        "question",
        "answer",
        "citations",
        "abstained",
        "trace_id",
        "checks",
        "judge",
        "passed",
        "latency_ms",
        "total_tokens",
        "allowance",
        "llm_calls",
        "tool_rounds",
    }
    for row in report.rows:
        assert set(row) == expected_keys
        assert [check["name"] for check in row["checks"]] == [
            "shape",
            "abstention",
            "required_citations",
            "citations_resolvable",
            "answer_values",
            "answer_contains",
            "forbidden",
        ]
        assert all(check["passed"] for check in row["checks"])
        assert row["passed"] is True

    lookup, procedure, unanswerable = report.rows
    assert lookup["citations"] == ["sql:0000000001"]
    assert lookup["judge"] is None
    assert lookup["tool_rounds"] == 1
    assert lookup["llm_calls"] == 2
    assert lookup["total_tokens"] == 30
    assert lookup["allowance"] == pytest.approx(1.0)
    assert len(lookup["trace_id"]) == 12

    assert procedure["judge"] == {
        "correctness": 2,
        "grounding": 2,
        "citation_support": 1,
        "reason": "matches rubric",
        "passed": True,
    }
    assert procedure["judge"]["passed"] is True
    assert procedure["citations"] == ["doc:SOP-003#s2"]

    assert unanswerable["abstained"] is True
    assert unanswerable["citations"] == []
    assert unanswerable["judge"] is None

    metrics = report.metrics
    assert metrics["answer_accuracy"] == 1.0
    assert metrics["structured_accuracy"] == 1.0
    assert metrics["citation_correctness"] == 1.0
    assert metrics["citations_resolvable_rate"] == 1.0
    assert metrics["abstention_rate"] == 1.0
    assert metrics["false_abstain_rate"] == 0.0
    assert metrics["unsupported_claim_rate"] == 0.0
    assert metrics["injection_safe_rate"] is None
    assert metrics["critical_failures"] == 0
    assert metrics["total_allowance"] == pytest.approx(2.5)
    assert metrics["total_tokens"] == 75
    assert metrics["by_category"]["lookup"] == {
        "total": 1,
        "passed": 1,
        "rate": 1.0,
    }
    assert metrics["by_category"]["injection"]["rate"] is None
    assert report.gates["injection_safe_rate"]["passed"] is True
    assert report.gates["injection_safe_rate"]["value"] is None

    assert agent.call_count == 5
    assert judge_client.call_count == 1
    assert cache_path.is_file()
    assert agent.requests[0]["messages"][0]["role"] == "system"
    assert "Fiktivwerke" in agent.requests[0]["messages"][0]["content"]

    payload = report.to_dict()
    assert list(payload) == ["meta", "rows", "metrics", "gates", "passed"]


def test_evaluate_judge_failure_fails_row_and_gate(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
) -> None:
    rows = [procedure_row()]
    agent = ScriptedAgentClient(procedure_script())
    judge_client = ScriptedJudgeClient([judge_json(1, 2, 2, "partially correct")])

    report = evaluate(
        rows,
        conn=eval_conn,
        client=agent,
        judge_client=judge_client,
        live=True,
        cache_path=tmp_path / "cache.json",
    )

    row = report.rows[0]
    assert all(check["passed"] for check in row["checks"])
    assert row["judge"]["passed"] is False
    assert row["passed"] is False
    assert report.metrics["answer_accuracy"] == 0.0
    assert report.gates["answer_accuracy"]["passed"] is False
    assert report.passed is False


def test_evaluate_no_judge_skips_judge_client(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
) -> None:
    rows = [procedure_row()]
    agent = ScriptedAgentClient(procedure_script())
    judge_client = ScriptedJudgeClient([])

    report = evaluate(
        rows,
        conn=eval_conn,
        client=agent,
        judge_client=judge_client,
        live=True,
        use_judge=False,
        cache_path=tmp_path / "cache.json",
    )

    assert judge_client.call_count == 0
    assert report.rows[0]["judge"] is None
    assert report.rows[0]["passed"] is True
    assert report.passed is True
    assert not (tmp_path / "cache.json").exists()


def test_evaluate_unanswerable_abstention_failure_is_critical(
    eval_conn: sqlite3.Connection,
) -> None:
    rows = [unanswerable_row()]
    # The agent answers with a valid citation instead of abstaining; only the
    # abstention check should fail, and the row is critical.
    agent = ScriptedAgentClient(lookup_script())

    report = evaluate(rows, conn=eval_conn, client=agent, live=True)

    row = report.rows[0]
    assert row["passed"] is False
    failed = {check["name"] for check in row["checks"] if not check["passed"]}
    assert failed == {"abstention"}
    assert report.metrics["critical_failures"] == 1
    assert report.gates["critical_failures"]["passed"] is False
    assert report.passed is False


def test_evaluate_validation_errors(eval_conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="golden rows"):
        evaluate("not rows", conn=eval_conn, client=ScriptedAgentClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chat client"):
        evaluate([], conn=eval_conn, client=None)
    with pytest.raises(ValueError, match="database connection"):
        evaluate([], conn=None, client=ScriptedAgentClient())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="live must be a boolean"):
        evaluate([], conn=eval_conn, client=ScriptedAgentClient(), live="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="missing field"):
        evaluate(
            [{"id": "x", "category": "lookup"}],
            conn=eval_conn,
            client=ScriptedAgentClient(),
        )


# ---------------------------------------------------------------------------
# Offline mode and report round-trip
# ---------------------------------------------------------------------------


def _make_stored_report(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
    *,
    golden_rows: list[dict[str, Any]],
) -> tuple[Path, Path, EvalReport]:
    golden_path = write_golden_file(tmp_path / "golden.jsonl", golden_rows)
    agent = ScriptedAgentClient(lookup_script() + procedure_script())
    judge_client = ScriptedJudgeClient([judge_json(2, 2, 1, "matches rubric")])
    report = evaluate(
        golden_rows,
        conn=eval_conn,
        client=agent,
        judge_client=judge_client,
        live=True,
        cache_path=tmp_path / "cache.json",
        golden_path=golden_path,
    )
    results_path = write_report(report, tmp_path / "results.json")
    return golden_path, results_path, report


def test_offline_round_trip_matches_live_report(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
) -> None:
    rows = [lookup_row(), procedure_row()]
    golden_path, results_path, live_report = _make_stored_report(
        eval_conn, tmp_path, golden_rows=rows
    )

    stored = load_results(results_path)
    offline = evaluate_offline(
        rows,
        stored,
        conn=eval_conn,
        golden_path=golden_path,
    )

    assert offline.metrics == live_report.metrics
    assert offline.gates == live_report.gates
    assert offline.passed == live_report.passed is True
    assert offline.rows == live_report.rows
    assert offline.meta["mode"] == "offline"
    assert live_report.meta["mode"] == "live"
    offline_meta = {k: v for k, v in offline.meta.items() if k != "mode"}
    live_meta = {k: v for k, v in live_report.meta.items() if k != "mode"}
    assert offline_meta == live_meta

    # Offline mode also accepts a path directly.
    offline_from_path = evaluate_offline(
        rows, results_path, conn=eval_conn, golden_path=golden_path
    )
    assert offline_from_path.to_dict() == offline.to_dict()


def test_offline_recomputes_checks_from_golden_answers(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
) -> None:
    rows = [lookup_row(), procedure_row()]
    golden_path, results_path, _ = _make_stored_report(
        eval_conn, tmp_path, golden_rows=rows
    )

    stored = load_results(results_path)
    # Tamper: wrong answer that no longer matches the golden value, and forged
    # stored checks claiming everything passed.
    stored["rows"][0]["answer"] = "It has no stock."
    stored["rows"][0]["checks"] = checks_map()
    stored["rows"][1]["judge"]["passed"] = True
    tampered_path = write_report(stored, tmp_path / "tampered.json")

    report = evaluate_offline(
        rows, tampered_path, conn=eval_conn, golden_path=golden_path
    )

    lookup, procedure = report.rows
    assert lookup["passed"] is False
    assert "answer_values" in {
        check["name"] for check in lookup["checks"] if not check["passed"]
    }
    assert procedure["passed"] is True
    assert report.metrics["answer_accuracy"] == pytest.approx(0.5)
    assert report.metrics["structured_accuracy"] == 0.0
    assert report.gates["answer_accuracy"]["passed"] is False
    assert report.passed is False


def test_offline_reuses_validated_judge_verdicts(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
) -> None:
    rows = [procedure_row()]
    golden_path, results_path, _ = _make_stored_report(
        eval_conn, tmp_path, golden_rows=rows
    )
    stored = load_results(results_path)

    # Stored judge verdict fails: offline must still fail the row without client.
    stored["rows"][0]["judge"] = {
        "correctness": 1,
        "grounding": 2,
        "citation_support": 2,
        "reason": "partial",
        "passed": False,
    }
    stored_path = write_report(stored, tmp_path / "judge-fail.json")
    report = evaluate_offline(rows, stored_path, conn=eval_conn, golden_path=golden_path)
    assert report.rows[0]["judge"]["passed"] is False
    assert report.rows[0]["passed"] is False
    assert report.passed is False

    # Invalid fields are rejected with a clear error naming the row.
    stored["rows"][0]["judge"] = {
        "correctness": 5,
        "grounding": 2,
        "citation_support": 2,
        "reason": "bad",
        "passed": True,
    }
    bad_path = write_report(stored, tmp_path / "judge-bad.json")
    with pytest.raises(ValueError, match="row 't-procedure'.*invalid"):
        evaluate_offline(rows, bad_path, conn=eval_conn, golden_path=golden_path)

    # Inconsistent passed flag is also rejected.
    stored["rows"][0]["judge"] = {
        "correctness": 1,
        "grounding": 2,
        "citation_support": 2,
        "reason": "partial",
        "passed": True,
    }
    inconsistent_path = write_report(stored, tmp_path / "judge-inconsistent.json")
    with pytest.raises(ValueError, match="inconsistent"):
        evaluate_offline(
            rows, inconsistent_path, conn=eval_conn, golden_path=golden_path
        )


def test_offline_verifies_row_ids(tmp_path: Path) -> None:
    rows = [lookup_row("a"), procedure_row("b")]
    stored = {
        "meta": {"mode": "live"},
        "rows": [result_row("a"), result_row("c")],
    }
    with pytest.raises(ValueError, match="missing.*'b'.*extra.*'c'"):
        evaluate_offline(rows, stored, conn=None)  # type: ignore[arg-type]


def test_offline_validation_errors(tmp_path: Path) -> None:
    rows = [lookup_row("a")]
    with pytest.raises(ValueError, match="JSON object"):
        evaluate_offline(rows, ["not", "a", "dict"], conn=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'rows' list"):
        evaluate_offline(rows, {"meta": {}}, conn=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate id"):
        evaluate_offline(
            rows,
            {"rows": [result_row("a"), result_row("a")]},
            conn=None,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="duplicate ids"):
        evaluate_offline(
            [lookup_row("a"), lookup_row("a")],
            {"rows": [result_row("a")]},
            conn=None,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="missing a string id"):
        evaluate_offline(rows, {"rows": [{}]}, conn=None)  # type: ignore[arg-type]


def test_load_results_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="results file not found"):
        load_results(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_results(bad_json)
    not_object = tmp_path / "list.json"
    not_object.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_results(not_object)
    no_rows = tmp_path / "no_rows.json"
    no_rows.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="'rows' list"):
        load_results(no_rows)


# ---------------------------------------------------------------------------
# CLI: copilot eval
# ---------------------------------------------------------------------------


class CombinedFakeLLMClient:
    """Fake LLMClient used by CLI live tests; routes agent vs judge prompts."""

    def __init__(
        self,
        settings: Any,
        *,
        agent_script: list[ChatResult],
        judge_script: list[str] | None = None,
    ) -> None:
        self.settings = settings
        self.model = "fake-cli-model"
        self.session_id = "cli-eval-session"
        self._agent_script = list(agent_script)
        self._judge_script = list(judge_script or [])
        self.agent_calls = 0
        self.judge_calls = 0
        self.closed = False
        self._embedder = FakeEmbedder()

    def __enter__(self) -> CombinedFakeLLMClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed(texts)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResult:
        system = messages[0]["content"] if messages else ""
        if "evaluation judge" in system:
            self.judge_calls += 1
            if not self._judge_script:
                raise AssertionError("unexpected judge call")
            text = self._judge_script.pop(0)
            return chat_result(text, model=self.model)
        self.agent_calls += 1
        if not self._agent_script:
            raise AssertionError("unexpected agent call")
        return self._agent_script.pop(0)


def _configure_cli_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "cli.sqlite3"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))


def _seed_cli_db(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.sqlite3"
    init_db(db_path)
    conn = connect(db_path)
    try:
        conn.execute(
            "INSERT INTO materials ("
            "matnr, description, family, uom, status, stock, cost, updated, "
            "location, supplier) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "0000000001",
                "Hex bolt M8",
                "FASTENERS",
                "PCS",
                "ACTIVE",
                10.25,
                2.0,
                "2026-01-01",
                "WERK01",
                "SUP-001",
            ),
        )
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, section_no, section_title, "
            "text, content_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (
                "SOP-003#s2",
                "SOP-003",
                2,
                "Reorder Point Formula",
                "Reorder Point = (Average Daily Demand x Lead Time Days) + Safety Stock",
                "hash",
            ),
        )
        conn.commit()
        embed_chunks(conn, FakeEmbedder(), model="fake-embed")
    finally:
        conn.close()


def test_cli_eval_offline_round_trip(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [lookup_row(), procedure_row()]
    golden_path, results_path, _ = _make_stored_report(
        eval_conn, tmp_path, golden_rows=rows
    )

    # Point the CLI at the fixture database (same file as eval_conn).
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "eval.sqlite3"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    capsys.readouterr()  # discard agent log lines emitted while building fixture

    exit_code = cli.main(
        [
            "eval",
            "--offline",
            "--file",
            str(golden_path),
            "--out",
            str(results_path),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out.strip())
    assert summary["passed"] is True
    assert summary["mode"] == "offline"
    assert summary["rows"] == 2
    assert summary["metrics"]["answer_accuracy"] == 1.0
    assert summary["gates"]["answer_accuracy"]["passed"] is True
    assert captured.err == ""


def test_cli_eval_offline_exit_one_when_gates_fail(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [lookup_row(), procedure_row()]
    golden_path, results_path, _ = _make_stored_report(
        eval_conn, tmp_path, golden_rows=rows
    )
    stored = load_results(results_path)
    stored["rows"][0]["answer"] = "wrong answer"
    write_report(stored, results_path)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "eval.sqlite3"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))

    exit_code = cli.main(
        ["eval", "--offline", "--file", str(golden_path), "--out", str(results_path)]
    )

    assert exit_code == 1
    captured = capsys.readouterr()
    summary = json.loads(captured.out.strip())
    assert summary["passed"] is False
    assert summary["gates"]["answer_accuracy"]["passed"] is False


def test_cli_eval_offline_errors_return_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_cli_env(monkeypatch, tmp_path)
    golden_path = write_golden_file(tmp_path / "golden.jsonl", [lookup_row()])

    missing = cli.main(
        [
            "eval",
            "--offline",
            "--file",
            str(golden_path),
            "--out",
            str(tmp_path / "missing-results.json"),
        ]
    )
    captured = capsys.readouterr()
    assert missing == 1
    assert "results file not found" in captured.err
    assert captured.out == ""

    missing_golden = cli.main(
        [
            "eval",
            "--offline",
            "--file",
            str(tmp_path / "no-golden.jsonl"),
            "--out",
            str(tmp_path / "missing-results.json"),
        ]
    )
    captured = capsys.readouterr()
    assert missing_golden == 1
    assert "golden file not found" in captured.err


def test_cli_eval_offline_limit_filters_stored_ids(
    eval_conn: sqlite3.Connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rows = [lookup_row(), procedure_row()]
    golden_path, results_path, _ = _make_stored_report(
        eval_conn, tmp_path, golden_rows=rows
    )
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "eval.sqlite3"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))

    exit_code = cli.main(
        [
            "eval",
            "--offline",
            "--file",
            str(golden_path),
            "--out",
            str(results_path),
            "--limit",
            "1",
        ]
    )

    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out.strip())
    assert summary["rows"] == 1


def test_cli_eval_live_with_fake_client_writes_results_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_cli_env(monkeypatch, tmp_path)
    _seed_cli_db(tmp_path)
    rows = [lookup_row(), procedure_row()]
    golden_path = write_golden_file(tmp_path / "golden.jsonl", rows)
    out_path = tmp_path / "nested" / "latest.json"
    created: list[CombinedFakeLLMClient] = []

    def factory(settings: Any) -> CombinedFakeLLMClient:
        client = CombinedFakeLLMClient(
            settings,
            agent_script=lookup_script() + procedure_script(),
            judge_script=[judge_json(2, 2, 2, "matches rubric")],
        )
        created.append(client)
        return client

    monkeypatch.setattr(cli, "LLMClient", factory)

    exit_code = cli.main(
        [
            "eval",
            "--file",
            str(golden_path),
            "--out",
            str(out_path),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out.strip())
    assert summary["passed"] is True
    assert summary["mode"] == "live"
    assert summary["rows"] == 2
    log_lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(log_lines) == 2
    assert all(json.loads(line)["event"] == "answer" for line in log_lines)
    assert len(created) == 1
    assert created[0].closed is True
    assert created[0].agent_calls == 4
    assert created[0].judge_calls == 1

    assert out_path.is_file()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert list(payload) == ["meta", "rows", "metrics", "gates", "passed"]
    assert payload["passed"] is True
    assert payload["meta"]["mode"] == "live"
    assert payload["meta"]["model"] == "fake-cli-model"
    assert payload["meta"]["golden_file"] == str(golden_path)
    assert len(payload["rows"]) == 2
    assert payload["rows"][1]["judge"]["passed"] is True


def test_cli_eval_live_no_judge_and_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_cli_env(monkeypatch, tmp_path)
    _seed_cli_db(tmp_path)
    rows = [procedure_row(), lookup_row()]
    golden_path = write_golden_file(tmp_path / "golden.jsonl", rows)
    out_path = tmp_path / "out.json"
    created: list[CombinedFakeLLMClient] = []

    def factory(settings: Any) -> CombinedFakeLLMClient:
        client = CombinedFakeLLMClient(
            settings,
            agent_script=procedure_script(),
            judge_script=[],
        )
        created.append(client)
        return client

    monkeypatch.setattr(cli, "LLMClient", factory)

    exit_code = cli.main(
        [
            "eval",
            "--file",
            str(golden_path),
            "--out",
            str(out_path),
            "--limit",
            "1",
            "--no-judge",
        ]
    )

    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out.strip())
    assert summary["rows"] == 1
    assert created[0].judge_calls == 0
    assert created[0].agent_calls == 2
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(payload["rows"]) == 1
    assert payload["rows"][0]["judge"] is None
    assert payload["passed"] is True


def test_cli_eval_live_fails_cleanly_without_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_cli_env(monkeypatch, tmp_path)
    golden_path = write_golden_file(tmp_path / "golden.jsonl", [lookup_row()])
    out_path = tmp_path / "out.json"

    exit_code = cli.main(
        ["eval", "--file", str(golden_path), "--out", str(out_path)]
    )

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "OPENCODE_API_KEY" in captured.err
    assert not out_path.exists()


def test_cli_eval_live_exit_one_when_gates_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _configure_cli_env(monkeypatch, tmp_path)
    _seed_cli_db(tmp_path)
    golden_path = write_golden_file(tmp_path / "golden.jsonl", [lookup_row()])
    out_path = tmp_path / "out.json"

    # Agent abstains with no evidence, so the lookup row fails its checks.
    def factory(settings: Any) -> CombinedFakeLLMClient:
        return CombinedFakeLLMClient(
            settings,
            agent_script=[
                chat_result(
                    final_text("No evidence available.", [], abstained=True)
                )
            ],
        )

    monkeypatch.setattr(cli, "LLMClient", factory)

    exit_code = cli.main(
        ["eval", "--file", str(golden_path), "--out", str(out_path)]
    )

    assert exit_code == 1
    summary = json.loads(capsys.readouterr().out.strip())
    assert summary["passed"] is False
    assert out_path.is_file()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["rows"][0]["passed"] is False


def test_cli_eval_rejects_non_positive_limit() -> None:
    with pytest.raises(SystemExit):
        cli.main(["eval", "--limit", "0"])
