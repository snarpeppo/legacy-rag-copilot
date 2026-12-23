"""Read-only query helpers for the copilot store."""

from __future__ import annotations

import sqlite3
from typing import Any

_LOOKUP_MATERIAL_SQL = """
SELECT matnr, description, family, uom, status, stock, cost, updated, location, supplier
FROM materials
WHERE matnr = ?
"""

_AGGREGATE_STOCK_SQL = """
SELECT COUNT(*) AS count,
       ROUND(COALESCE(SUM(stock), 0), 2) AS total_stock
FROM materials
WHERE (? IS NULL OR family = ?)
  AND (? IS NULL OR location = ?)
"""


def lookup_material(conn: sqlite3.Connection, matnr: str) -> dict[str, Any] | None:
    """Return one material as a dict, or None when it does not exist."""
    row = conn.execute(_LOOKUP_MATERIAL_SQL, (matnr,)).fetchone()
    return dict(row) if row is not None else None


def aggregate_stock(
    conn: sqlite3.Connection,
    *,
    family: str | None = None,
    location: str | None = None,
) -> dict[str, int | float]:
    """Count materials and sum stock, optionally filtered by family and location."""
    row = conn.execute(
        _AGGREGATE_STOCK_SQL,
        (family, family, location, location),
    ).fetchone()
    return {
        "count": int(row["count"]),
        "total_stock": float(row["total_stock"]),
    }
