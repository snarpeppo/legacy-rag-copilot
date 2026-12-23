"""Tests for agent-facing tools, schemas and CLI search errors."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from copilot.cli import main
from copilot.config import Settings
from copilot.ingest.pipeline import ingest
from copilot.store.db import connect, init_db
from copilot.store.retrieval import embed_chunks
from copilot.store.tools import (
    TOOL_SCHEMAS,
    aggregate_stock,
    aggregate_stock_tool,
    lookup_materials,
    search_docs_tool,
)
from tests.conftest import FakeEmbedder

_MATERIAL_ROWS = [
    (
        "0000000001",
        "Hex bolt M8",
        "FASTENERS",
        "PCS",
        "ACTIVE",
        10.25,
        0.50,
        "2026-01-01",
        "WERK01",
        "SUP-001",
    ),
    (
        "0000000002",
        "Hex nut M8",
        "FASTENERS",
        "PCS",
        "BLOCKED",
        20.50,
        0.25,
        "2026-01-02",
        "WERK02",
        "SUP-002",
    ),
    (
        "0000000003",
        "Radial shaft seal 25x47x7",
        "SEALS",
        "PCS",
        "ACTIVE",
        100.00,
        35.00,
        "2026-01-03",
        "WERK01",
        "SUP-003",
    ),
]


@pytest.fixture
def tools_conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    path = tmp_path / "tools.sqlite3"
    init_db(path)
    conn = connect(path)
    conn.executemany(
        "INSERT INTO materials ("
        "matnr, description, family, uom, status, stock, cost, updated, location, supplier"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        _MATERIAL_ROWS,
    )
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture(scope="module")
def ingested_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    tmp_path = tmp_path_factory.mktemp("search_tools")
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        database_path=tmp_path / "copilot.sqlite3",
    )
    ingest(42, settings)
    return settings


def test_lookup_materials_by_matnr(tools_conn: sqlite3.Connection) -> None:
    result = lookup_materials(tools_conn, matnr="0000000001")

    assert result["count"] == 1
    assert result["citations"] == ["sql:0000000001"]
    assert result["materials"] == [
        {
            "matnr": "0000000001",
            "description": "Hex bolt M8",
            "family": "FASTENERS",
            "uom": "PCS",
            "status": "ACTIVE",
            "stock": 10.25,
            "cost": 0.5,
            "updated": "2026-01-01",
            "location": "WERK01",
            "supplier": "SUP-001",
            "citation": "sql:0000000001",
        }
    ]


def test_lookup_materials_by_text_limit_and_filters(
    tools_conn: sqlite3.Connection,
) -> None:
    by_text = lookup_materials(tools_conn, text="hex")
    assert by_text["count"] == 2
    assert [item["matnr"] for item in by_text["materials"]] == [
        "0000000001",
        "0000000002",
    ]
    assert by_text["citations"] == ["sql:0000000001", "sql:0000000002"]

    assert lookup_materials(tools_conn, text="HEX BOLT")["count"] == 1
    assert lookup_materials(tools_conn, text="hex", limit=1)["count"] == 1
    assert lookup_materials(tools_conn, text="no such text") == {
        "count": 0,
        "materials": [],
        "citations": [],
    }
    assert lookup_materials(tools_conn, matnr="0000000002", text="bolt")["count"] == 0
    assert lookup_materials(tools_conn, matnr="0000000002", text="nut")["count"] == 1


def test_lookup_materials_treats_sql_and_wildcards_as_literal_data(
    tools_conn: sqlite3.Connection,
) -> None:
    injected = "0000000001'; DROP TABLE materials; --"

    assert lookup_materials(tools_conn, matnr=injected)["count"] == 0
    assert lookup_materials(tools_conn, text="%")["count"] == 0
    assert lookup_materials(tools_conn, text="' OR '1'='1")["count"] == 0
    assert lookup_materials(tools_conn, matnr="0000000001")["count"] == 1
    assert tools_conn.execute("SELECT COUNT(*) FROM materials").fetchone()[0] == 3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({}, "provide matnr or text", id="no-args"),
        pytest.param({"matnr": "  ", "text": "  "}, "provide matnr or text", id="blank"),
        pytest.param({"matnr": "0000000001", "limit": 0}, "limit", id="limit-zero"),
        pytest.param({"matnr": "0000000001", "limit": 26}, "limit", id="limit-high"),
        pytest.param({"matnr": "0000000001", "limit": True}, "limit", id="limit-bool"),
        pytest.param({"matnr": 123}, "matnr", id="matnr-type"),
        pytest.param({"text": "x" * 201}, "text", id="text-long"),
        pytest.param({"matnr": "0" * 51}, "matnr", id="matnr-long"),
    ],
)
def test_lookup_materials_validates_arguments(
    tools_conn: sqlite3.Connection,
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        lookup_materials(tools_conn, **kwargs)  # type: ignore[arg-type]


def test_aggregate_stock_tool_matches_query_helper(
    tools_conn: sqlite3.Connection,
) -> None:
    assert aggregate_stock_tool(tools_conn) == {
        "count": 3,
        "total_stock": 130.75,
        "family": None,
        "location": None,
        "citation": "sql:aggregate",
    }
    assert aggregate_stock_tool(tools_conn, family="FASTENERS") == {
        "count": 2,
        "total_stock": 30.75,
        "family": "FASTENERS",
        "location": None,
        "citation": "sql:aggregate(family=FASTENERS)",
    }
    assert aggregate_stock_tool(tools_conn, family="FASTENERS", location="WERK01") == {
        "count": 1,
        "total_stock": 10.25,
        "family": "FASTENERS",
        "location": "WERK01",
        "citation": "sql:aggregate(family=FASTENERS,location=WERK01)",
    }
    assert aggregate_stock_tool(tools_conn, family="NOPE")["citation"] == (
        "sql:aggregate(family=NOPE)"
    )
    assert aggregate_stock(tools_conn, family="FASTENERS") == {
        "count": 2,
        "total_stock": 30.75,
    }
    with pytest.raises(ValueError, match="family"):
        aggregate_stock_tool(tools_conn, family=123)  # type: ignore[arg-type]


def test_tool_schemas_are_openai_function_shapes() -> None:
    assert isinstance(TOOL_SCHEMAS, list)
    assert len(TOOL_SCHEMAS) == 3
    encoded = json.dumps(TOOL_SCHEMAS)
    assert "lookup_materials" in encoded

    by_name = {tool["function"]["name"]: tool["function"] for tool in TOOL_SCHEMAS}
    assert set(by_name) == {"lookup_materials", "aggregate_stock", "search_docs"}
    for tool in by_name.values():
        assert tool["description"]
        assert tool["parameters"]["type"] == "object"
        assert tool["parameters"]["additionalProperties"] is False
        assert isinstance(tool["parameters"]["properties"], dict)

    lookup = by_name["lookup_materials"]["parameters"]["properties"]
    assert lookup["limit"]["maximum"] == 25
    assert {"matnr", "text", "limit"} <= set(lookup)
    search = by_name["search_docs"]["parameters"]
    assert search["required"] == ["query"]
    assert search["properties"]["k"]["maximum"] == 10
    assert "citation" in by_name["lookup_materials"]["description"].lower()
    assert "citation" in by_name["aggregate_stock"]["description"].lower()
    assert "citation" in by_name["search_docs"]["description"].lower()


def test_search_docs_tool_returns_hits_and_citations(
    ingested_settings: Settings,
) -> None:
    embedder = FakeEmbedder()
    conn = connect(ingested_settings.database_path)
    try:
        embed_chunks(conn, embedder, model="fake-1")
        result = search_docs_tool(
            conn,
            embedder,
            "  reorder point formula average daily demand lead time days safety stock  ",
            k=3,
        )

        assert result["query"] == (
            "reorder point formula average daily demand lead time days safety stock"
        )
        assert result["count"] == 3
        assert len(result["hits"]) == 3
        assert [hit["citation"] for hit in result["hits"]] == result["citations"]
        top = result["hits"][0]
        assert top["chunk_id"] == "SOP-003#s2"
        assert top["doc_id"] == "SOP-003"
        assert top["section_no"] == 2
        assert top["citation"] == "doc:SOP-003#s2"
        assert "Reorder Point = (Average Daily Demand x Lead Time Days) + Safety Stock" in top["text"]
        assert isinstance(top["score"], float)
        assert json.dumps(result)

        with pytest.raises(ValueError, match="query"):
            search_docs_tool(conn, embedder, "   ")
        with pytest.raises(ValueError, match="query"):
            search_docs_tool(conn, embedder, "x" * 501)
        with pytest.raises(ValueError, match="k must be"):
            search_docs_tool(conn, embedder, "reorder point", k=0)
        with pytest.raises(ValueError, match="k must be"):
            search_docs_tool(conn, embedder, "reorder point", k=11)
    finally:
        conn.close()


def test_tools_on_ingested_database(ingested_settings: Settings) -> None:
    conn = connect(ingested_settings.database_path, read_only=True)
    try:
        first_matnr = conn.execute(
            "SELECT matnr FROM materials ORDER BY matnr LIMIT 1"
        ).fetchone()["matnr"]
        found = lookup_materials(conn, matnr=first_matnr)
        assert found["count"] == 1
        assert found["materials"][0]["matnr"] == first_matnr
        assert found["citations"] == [f"sql:{first_matnr}"]
        assert found["materials"][0]["citation"] == f"sql:{first_matnr}"

        bolts = lookup_materials(conn, text="bolt", limit=5)
        assert bolts["count"] >= 1
        assert all("bolt" in item["description"].lower() for item in bolts["materials"])
        assert all(item["citation"] == f"sql:{item['matnr']}" for item in bolts["materials"])

        aggregate = aggregate_stock_tool(conn, family="FASTENERS")
        direct = conn.execute(
            "SELECT COUNT(*) AS count, ROUND(COALESCE(SUM(stock), 0), 2) AS total_stock "
            "FROM materials WHERE family = 'FASTENERS'"
        ).fetchone()
        assert aggregate["count"] == direct["count"]
        assert aggregate["total_stock"] == pytest.approx(direct["total_stock"])
        assert aggregate["citation"] == "sql:aggregate(family=FASTENERS)"
    finally:
        conn.close()


def test_cli_search_errors_without_vectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "search.sqlite3"
    init_db(db_path)
    conn = connect(db_path)
    conn.execute(
        "INSERT INTO chunks "
        "(chunk_id, doc_id, section_no, section_title, text, content_hash) "
        "VALUES ('SOP-003#s2', 'SOP-003', 2, 'Reorder Point Formula', 'text', 'hash')"
    )
    conn.commit()
    conn.close()
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))

    exit_code = main(["search", "reorder point"])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "copilot embed" in captured.err
