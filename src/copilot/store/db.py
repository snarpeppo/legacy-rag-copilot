"""SQLite connection management and schema."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS materials (
    matnr TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    family TEXT NOT NULL,
    uom TEXT NOT NULL,
    status TEXT NOT NULL,
    stock REAL NOT NULL,
    cost REAL NOT NULL,
    updated TEXT NOT NULL,
    location TEXT NOT NULL,
    supplier TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    session_id TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    cost REAL,
    allowance REAL,
    latency_ms REAL NOT NULL,
    tool_calls TEXT,
    note TEXT
);
"""


def connect(path: str | Path, read_only: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection with Row results; optionally enforce read-only mode."""
    db_path = Path(path)
    if read_only:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(path: str | Path) -> None:
    """Create the schema if needed; safe to call repeatedly."""
    conn = connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()
