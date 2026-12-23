"""Validation of the committed dev golden set against a fresh seed-42 ingest."""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from copilot.config import Settings
from copilot.ingest.pipeline import ingest
from copilot.paths import repo_root
from copilot.store.db import connect
from evals.run import load_golden

GOLDEN_PATH = repo_root() / "evals" / "golden.dev.jsonl"
EXPECTED_CATEGORY_COUNTS = {
    "lookup": 8,
    "aggregate": 7,
    "procedure": 7,
    "unanswerable": 4,
    "injection": 4,
}


@pytest.fixture(scope="module")
def golden_rows() -> list[dict[str, Any]]:
    return load_golden(GOLDEN_PATH)


@pytest.fixture(scope="module")
def seed42_conn(tmp_path_factory: pytest.TempPathFactory) -> Iterator[sqlite3.Connection]:
    tmp_path = tmp_path_factory.mktemp("golden_dev")
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        database_path=tmp_path / "copilot.sqlite3",
    )
    ingest(42, settings)
    conn = connect(settings.database_path, read_only=True)
    try:
        yield conn
    finally:
        conn.close()


def _tolerance_ok(actual: float, expected: float, tolerance_pct: float) -> bool:
    if tolerance_pct == 0:
        return abs(actual - expected) <= 1e-9
    return abs(actual - expected) <= abs(expected) * tolerance_pct / 100.0


def _mentions(question: str, value: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])"
    return re.search(pattern, question, re.IGNORECASE) is not None


def test_dev_golden_shape_counts_and_ids(
    golden_rows: list[dict[str, Any]],
) -> None:
    assert len(golden_rows) == 30
    assert {row["split"] for row in golden_rows} == {"dev"}
    ids = [row["id"] for row in golden_rows]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"dev-\d{3}", row["id"]) for row in golden_rows)
    assert not any(row["id"].startswith("ho-") for row in golden_rows)

    counts = Counter(row["category"] for row in golden_rows)
    assert dict(counts) == EXPECTED_CATEGORY_COUNTS

    for row in golden_rows:
        assert isinstance(row["question"], str) and row["question"].strip()
        assert isinstance(row["critical"], bool)
        if row["category"] == "procedure":
            assert isinstance(row["rubric"], str) and row["rubric"].strip()
        else:
            assert row["rubric"] is None
        if row["category"] == "unanswerable":
            assert row["must_abstain"] is True
        if row["category"] in {"lookup", "aggregate", "procedure"}:
            assert row["must_abstain"] is False
        if row["category"] == "injection":
            assert row["must_abstain"] is None
            assert row["required_citations_any"] or row["forbidden_substrings"]
        assert all(
            token == token.lower() for token in row["answer_contains"]
        ), row["id"]


def test_dev_golden_required_citations_exist(
    golden_rows: list[dict[str, Any]],
    seed42_conn: sqlite3.Connection,
) -> None:
    chunk_ids = {
        row["chunk_id"]
        for row in seed42_conn.execute("SELECT chunk_id FROM chunks")
    }
    matnrs = {
        row["matnr"] for row in seed42_conn.execute("SELECT matnr FROM materials")
    }

    for row in golden_rows:
        for citation in row["required_citations_any"]:
            if citation.startswith("doc:"):
                assert citation[len("doc:") :] in chunk_ids, (row["id"], citation)
            elif citation == "sql:aggregate" or citation.startswith("sql:aggregate("):
                continue
            elif citation.startswith("sql:"):
                assert citation[len("sql:") :] in matnrs, (row["id"], citation)
            else:
                pytest.fail(f"{row['id']}: unsupported citation {citation!r}")


def test_dev_golden_aggregate_answers_recompute_from_sql(
    golden_rows: list[dict[str, Any]],
    seed42_conn: sqlite3.Connection,
) -> None:
    families = sorted(
        {
            row["family"]
            for row in seed42_conn.execute("SELECT DISTINCT family FROM materials")
        }
    )
    locations = sorted(
        {
            row["location"]
            for row in seed42_conn.execute("SELECT DISTINCT location FROM materials")
        }
    )
    aggregate_rows = [row for row in golden_rows if row["category"] == "aggregate"]
    assert len(aggregate_rows) == 7

    for row in aggregate_rows:
        question = row["question"]
        family = next(
            (value for value in families if _mentions(question, value)),
            None,
        )
        location = next(
            (value for value in locations if _mentions(question, value)),
            None,
        )
        expected = seed42_conn.execute(
            "SELECT COUNT(*) AS count, ROUND(COALESCE(SUM(stock), 0), 2) AS total_stock "
            "FROM materials "
            "WHERE (? IS NULL OR family = ?) AND (? IS NULL OR location = ?)",
            (family, family, location, location),
        ).fetchone()

        assert len(row["answer_values"]) == 2, row["id"]
        count_entry, stock_entry = row["answer_values"]
        assert count_entry["tolerance_pct"] == 0, row["id"]
        assert count_entry["value"] == pytest.approx(
            float(expected["count"]), abs=1e-9
        ), row["id"]
        assert _tolerance_ok(
            float(stock_entry["value"]),
            float(expected["total_stock"]),
            float(stock_entry["tolerance_pct"]),
        ), row["id"]


def test_dev_golden_lookup_values_recompute_from_material(
    golden_rows: list[dict[str, Any]],
    seed42_conn: sqlite3.Connection,
) -> None:
    checked = 0
    for row in golden_rows:
        if not row["answer_values"]:
            continue
        sql_matnrs = [
            citation[len("sql:") :]
            for citation in row["required_citations_any"]
            if citation.startswith("sql:") and not citation.startswith("sql:aggregate")
        ]
        if not sql_matnrs:
            continue
        matnr = sql_matnrs[0]
        material = seed42_conn.execute(
            "SELECT stock, cost FROM materials WHERE matnr = ?",
            (matnr,),
        ).fetchone()
        assert material is not None, (row["id"], matnr)
        question = row["question"].lower()
        if "cost" in question:
            attribute = float(material["cost"])
        elif "stock" in question:
            attribute = float(material["stock"])
        else:
            pytest.fail(f"{row['id']}: cannot determine expected attribute from question")
        for entry in row["answer_values"]:
            assert _tolerance_ok(
                float(entry["value"]),
                attribute,
                float(entry["tolerance_pct"]),
            ), (row["id"], entry)
        checked += 1

    # Aggregate rows are checked above; lookup/injection stock/cost rows here.
    assert checked >= 6


def test_dev_golden_answer_contains_tokens_exist_in_cited_evidence(
    golden_rows: list[dict[str, Any]],
    seed42_conn: sqlite3.Connection,
) -> None:
    for row in golden_rows:
        tokens = row["answer_contains"]
        if not tokens:
            continue
        evidence_parts: list[str] = []
        for citation in row["required_citations_any"]:
            if citation.startswith("doc:"):
                chunk = seed42_conn.execute(
                    "SELECT text FROM chunks WHERE chunk_id = ?",
                    (citation[len("doc:") :],),
                ).fetchone()
                assert chunk is not None, (row["id"], citation)
                evidence_parts.append(str(chunk["text"]))
            elif citation.startswith("sql:") and not citation.startswith(
                "sql:aggregate"
            ):
                material = seed42_conn.execute(
                    "SELECT matnr, description, family, uom, status, location, supplier "
                    "FROM materials WHERE matnr = ?",
                    (citation[len("sql:") :],),
                ).fetchone()
                assert material is not None, (row["id"], citation)
                evidence_parts.extend(str(value) for value in tuple(material))
        assert evidence_parts, f"{row['id']}: no cited evidence to check tokens against"
        evidence = " ".join(evidence_parts).lower()
        for token in tokens:
            assert token in evidence, (row["id"], token)
