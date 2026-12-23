"""Tests for the FastAPI application."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from copilot.api import create_app
from copilot.config import Settings
from copilot.store.db import connect, init_db

_MATERIAL = (
    "0000000042",
    "Hex bolt M8",
    "FASTEN",
    "EA",
    "ACT",
    1234.56,
    45.0,
    "2026-03-15",
    "A1",
    "ACME CORP",
)


@pytest.fixture
def api_client(tmp_path: Path) -> Iterator[TestClient]:
    db_path = tmp_path / "api.sqlite3"
    init_db(db_path)
    conn = connect(db_path)
    try:
        conn.execute(
            "INSERT INTO materials ("
            "matnr, description, family, uom, status, stock, cost, updated, location, supplier"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            _MATERIAL,
        )
        conn.commit()
    finally:
        conn.close()

    settings = Settings(_env_file=None, database_path=db_path)
    with TestClient(create_app(settings)) as client:
        yield client


def test_health_returns_ok(api_client: TestClient) -> None:
    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_get_material_returns_record(api_client: TestClient) -> None:
    response = api_client.get("/materials/0000000042")

    assert response.status_code == 200
    assert response.json() == {
        "matnr": "0000000042",
        "description": "Hex bolt M8",
        "family": "FASTEN",
        "uom": "EA",
        "status": "ACT",
        "stock": 1234.56,
        "cost": 45.0,
        "updated": "2026-03-15",
        "location": "A1",
        "supplier": "ACME CORP",
    }


def test_get_unknown_material_returns_404(api_client: TestClient) -> None:
    response = api_client.get("/materials/9999999999")

    assert response.status_code == 404
    assert response.json() == {"detail": "material not found"}


def test_get_material_with_injection_like_id_returns_404(
    api_client: TestClient,
) -> None:
    response = api_client.get("/materials/0000000042%27%20OR%20%271%27%3D%271")

    assert response.status_code == 404


def test_create_app_reads_settings_from_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "from-env.sqlite3"))

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
