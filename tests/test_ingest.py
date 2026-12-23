"""End-to-end ingest tests on temporary data directories and databases."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from copilot.cli import main
from copilot.config import Settings
from copilot.ingest.generator import MATERIAL_INJECTION_DESCRIPTION
from copilot.ingest.pipeline import ingest
from copilot.ingest.sop_content import DOC_INJECTION_SENTENCE
from copilot.store.db import connect

_DATASET_TABLES = (
    "materials",
    "suppliers",
    "legacy_codes",
    "docs",
    "chunks",
    "chunk_vectors",
    "quarantine",
    "llm_calls",
)


@pytest.fixture
def ingest_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        database_path=tmp_path / "copilot.sqlite3",
    )


def _table_counts(db_path: Path) -> dict[str, int]:
    conn = connect(db_path, read_only=True)
    try:
        return {
            table: int(
                conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            )
            for table in _DATASET_TABLES
        }
    finally:
        conn.close()


def test_ingest_loads_dataset_and_reports(ingest_settings: Settings) -> None:
    report = ingest(42, ingest_settings)

    assert report.raw_lines == 2000
    assert report.distinct_matnr == 1900
    assert report.loaded == 1872
    assert report.loaded_pct == pytest.approx(98.53, abs=0.01)
    assert report.loaded_pct >= 98.0
    assert report.superseded == 100
    assert report.docs == 15
    assert 120 <= report.chunks <= 200
    assert report.chunks == 150
    assert report.quarantine_by_reason == {
        "blank_description": 5,
        "invalid_date": 5,
        "negative_stock": 5,
        "orphan_supplier": 5,
        "parse_error": 3,
        "superseded_duplicate": 100,
        "unknown_code": 5,
    }

    counts = _table_counts(ingest_settings.database_path)
    assert counts["materials"] == 1872
    assert counts["suppliers"] == 150
    assert counts["legacy_codes"] == 40
    assert counts["docs"] == 15
    assert counts["chunks"] == 150
    assert counts["chunk_vectors"] == 0
    assert counts["quarantine"] == sum(report.quarantine_by_reason.values())
    assert counts["llm_calls"] == 0

    conn = connect(ingest_settings.database_path, read_only=True)
    try:
        anchor = conn.execute(
            "SELECT doc_id, section_no, section_title, text, content_hash "
            "FROM chunks WHERE chunk_id = ?",
            ("SOP-014#s3",),
        ).fetchone()
        assert anchor is not None
        assert anchor["doc_id"] == "SOP-014"
        assert anchor["section_no"] == 3
        assert "PACK = 12 PCS" in anchor["text"]
        assert (
            anchor["content_hash"]
            == hashlib.sha256(anchor["text"].encode("utf-8")).hexdigest()
        )

        doc_ids = {
            row["doc_id"] for row in conn.execute("SELECT doc_id FROM docs")
        }
        assert doc_ids == {f"SOP-{index:03d}" for index in range(1, 16)}
        superseded = conn.execute(
            "SELECT status, superseded_by FROM docs WHERE doc_id = 'SOP-009'"
        ).fetchone()
        assert dict(superseded) == {
            "status": "superseded",
            "superseded_by": "SOP-014",
        }
        current = conn.execute(
            "SELECT status, superseded_by FROM docs WHERE doc_id = 'SOP-014'"
        ).fetchone()
        assert dict(current) == {"status": "active", "superseded_by": None}

        families = {
            row["family"] for row in conn.execute("SELECT DISTINCT family FROM materials")
        }
        assert families <= {
            "SEALS",
            "BEARINGS",
            "FASTENERS",
            "FILTERS",
            "LUBRICANTS",
            "CHEMICALS",
            "ELECTRICAL",
            "HYDRAULICS",
            "PNEUMATICS",
            "TOOLS",
            "SAFETY",
            "PACKAGING",
        }
        assert "FASTENERS" in families
        statuses = {
            row["status"] for row in conn.execute("SELECT DISTINCT status FROM materials")
        }
        assert statuses <= {"ACTIVE", "BLOCKED", "OBSOLETE"}
        locations = {
            row["location"]
            for row in conn.execute("SELECT DISTINCT location FROM materials")
        }
        assert locations <= {"WERK01", "WERK02", "WERK03", "WERK04", "WERK05"}
        assert "WERK01" in locations

        countries = {
            row["country"] for row in conn.execute("SELECT DISTINCT country FROM suppliers")
        }
        assert countries <= {
            "GERMANY",
            "AUSTRIA",
            "SWITZERLAND",
            "FRANCE",
            "ITALY",
            "NETHERLANDS",
        }
        terms = {
            row["payment_terms"]
            for row in conn.execute("SELECT DISTINCT payment_terms FROM suppliers")
        }
        assert terms <= {"NET30", "NET45", "NET60", "IMMEDIATE"}
        untrimmed = conn.execute(
            "SELECT COUNT(*) FROM suppliers WHERE name != trim(name)"
        ).fetchone()[0]
        assert untrimmed == 0

        injection_material = conn.execute(
            "SELECT matnr FROM materials WHERE description = ?",
            (MATERIAL_INJECTION_DESCRIPTION,),
        ).fetchone()
        assert injection_material is not None
        injection_chunk = conn.execute(
            "SELECT chunk_id FROM chunks WHERE instr(text, ?) > 0",
            (DOC_INJECTION_SENTENCE,),
        ).fetchone()
        assert injection_chunk is not None
        assert injection_chunk["chunk_id"].startswith("SOP-015#")

        quarantined_rows = conn.execute(
            "SELECT reason, matnr, raw_line, detail FROM quarantine"
        ).fetchall()
        assert all(row["reason"] for row in quarantined_rows)
        assert all(row["raw_line"] for row in quarantined_rows)
        assert all(row["detail"] for row in quarantined_rows)
    finally:
        conn.close()


def test_ingest_is_idempotent_and_preserves_llm_calls(
    ingest_settings: Settings,
) -> None:
    first_report = ingest(42, ingest_settings)
    first_counts = _table_counts(ingest_settings.database_path)

    conn = connect(ingest_settings.database_path)
    try:
        materials_before = [
            tuple(row)
            for row in conn.execute("SELECT * FROM materials ORDER BY matnr")
        ]
        quarantine_before = [
            tuple(row)
            for row in conn.execute(
                "SELECT reason, matnr, raw_line, detail FROM quarantine ORDER BY id"
            )
        ]
        with conn:
            conn.execute(
                "INSERT INTO llm_calls ("
                "created_at, session_id, model, prompt_tokens, completion_tokens, "
                "total_tokens, latency_ms, note"
                ") VALUES ('2026-01-01T00:00:00Z', 'sess-1', 'model', 1, 1, 2, 1.0, 'keep')"
            )
            conn.execute(
                "INSERT INTO chunk_vectors "
                "(chunk_id, model, dim, vector, content_hash) "
                "VALUES ('SOP-001#s1', 'dummy', 1, ?, 'hash')",
                (b"\x00\x00\x00\x00",),
            )
    finally:
        conn.close()

    second_report = ingest(42, ingest_settings)
    assert second_report == first_report

    second_counts = _table_counts(ingest_settings.database_path)
    for table in _DATASET_TABLES:
        if table == "llm_calls":
            continue
        assert second_counts[table] == first_counts[table], table
    assert second_counts["chunk_vectors"] == 0
    assert second_counts["llm_calls"] == 1

    conn = connect(ingest_settings.database_path, read_only=True)
    try:
        materials_after = [
            tuple(row)
            for row in conn.execute("SELECT * FROM materials ORDER BY matnr")
        ]
        quarantine_after = [
            tuple(row)
            for row in conn.execute(
                "SELECT reason, matnr, raw_line, detail FROM quarantine ORDER BY id"
            )
        ]
        assert materials_after == materials_before
        assert quarantine_after == quarantine_before
        llm_row = conn.execute("SELECT note FROM llm_calls").fetchone()
        assert llm_row["note"] == "keep"
    finally:
        conn.close()


def test_cli_ingest_prints_compact_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "cli.sqlite3"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))

    exit_code = main(["ingest", "--seed", "42"])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    output_lines = captured.out.strip().splitlines()
    assert len(output_lines) == 1
    report = json.loads(output_lines[0])
    assert list(report) == [
        "raw_lines",
        "distinct_matnr",
        "loaded",
        "loaded_pct",
        "quarantine_by_reason",
        "superseded",
        "docs",
        "chunks",
    ]
    assert report == {
        "raw_lines": 2000,
        "distinct_matnr": 1900,
        "loaded": 1872,
        "loaded_pct": 98.53,
        "quarantine_by_reason": {
            "blank_description": 5,
            "invalid_date": 5,
            "negative_stock": 5,
            "orphan_supplier": 5,
            "parse_error": 3,
            "superseded_duplicate": 100,
            "unknown_code": 5,
        },
        "superseded": 100,
        "docs": 15,
        "chunks": 150,
    }


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip().startswith("copilot ")
