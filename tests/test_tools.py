"""Tests for the SQLite schema and read-only query tools."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from copilot.store.db import connect, init_db
from copilot.store.tools import aggregate_stock, lookup_material

_MATERIAL_ROWS = [
    (
        "0000000001",
        "Hex bolt",
        "FASTEN",
        "EA",
        "ACT",
        10.25,
        0.50,
        "2026-01-01",
        "A1",
        "ACME",
    ),
    (
        "0000000002",
        "Hex nut",
        "FASTEN",
        "EA",
        "ACT",
        20.50,
        0.25,
        "2026-01-02",
        "B2",
        "ACME",
    ),
    (
        "0000000003",
        "Gate valve",
        "FLUID",
        "EA",
        "OBS",
        100.00,
        35.00,
        "2026-01-03",
        "A1",
        "GLOBEX",
    ),
]


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    path = tmp_path / "materials.sqlite3"
    init_db(path)
    conn = connect(path)
    try:
        conn.executemany(
            "INSERT INTO materials ("
            "matnr, description, family, uom, status, stock, cost, updated, location, supplier"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            _MATERIAL_ROWS,
        )
        conn.commit()
    finally:
        conn.close()
    return path


@pytest.fixture
def conn(store_path: Path) -> Iterator[sqlite3.Connection]:
    connection = connect(store_path)
    try:
        yield connection
    finally:
        connection.close()


def test_lookup_material_hit(conn: sqlite3.Connection) -> None:
    result = lookup_material(conn, "0000000001")

    assert result == {
        "matnr": "0000000001",
        "description": "Hex bolt",
        "family": "FASTEN",
        "uom": "EA",
        "status": "ACT",
        "stock": 10.25,
        "cost": 0.5,
        "updated": "2026-01-01",
        "location": "A1",
        "supplier": "ACME",
    }


def test_lookup_material_miss_returns_none(conn: sqlite3.Connection) -> None:
    assert lookup_material(conn, "9999999999") is None


def test_lookup_material_treats_injection_like_input_as_data(
    conn: sqlite3.Connection,
) -> None:
    injected = "0000000001'; DROP TABLE materials; --"

    assert lookup_material(conn, injected) is None
    assert lookup_material(conn, "0000000001") is not None


def test_aggregate_stock_unfiltered(conn: sqlite3.Connection) -> None:
    assert aggregate_stock(conn) == {"count": 3, "total_stock": 130.75}


def test_aggregate_stock_by_family(conn: sqlite3.Connection) -> None:
    assert aggregate_stock(conn, family="FASTEN") == {
        "count": 2,
        "total_stock": 30.75,
    }


def test_aggregate_stock_by_location(conn: sqlite3.Connection) -> None:
    assert aggregate_stock(conn, location="A1") == {
        "count": 2,
        "total_stock": 110.25,
    }


def test_aggregate_stock_with_combined_filters(conn: sqlite3.Connection) -> None:
    assert aggregate_stock(conn, family="FASTEN", location="A1") == {
        "count": 1,
        "total_stock": 10.25,
    }


def test_aggregate_stock_no_matches(conn: sqlite3.Connection) -> None:
    assert aggregate_stock(conn, family="UNKNOWN") == {
        "count": 0,
        "total_stock": 0.0,
    }


def test_aggregate_stock_treats_injection_like_filter_as_data(
    conn: sqlite3.Connection,
) -> None:
    assert aggregate_stock(conn, family="FASTEN' OR '1'='1") == {
        "count": 0,
        "total_stock": 0.0,
    }


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "copilot.sqlite3"
    init_db(path)
    init_db(path)

    conn = connect(path, read_only=True)
    try:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    finally:
        conn.close()

    assert {"materials", "llm_calls"} <= tables


def test_read_only_connection_rejects_writes(store_path: Path) -> None:
    conn = connect(store_path, read_only=True)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute(
                "INSERT INTO materials ("
                "matnr, description, family, uom, status, stock, cost, updated, location, supplier"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "0000000099",
                    "Blocked",
                    "TEST",
                    "EA",
                    "ACT",
                    1.0,
                    1.0,
                    "2026-01-04",
                    "Z9",
                    "NONE",
                ),
            )
    finally:
        conn.close()
