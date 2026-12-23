"""FastAPI application exposing health and read-only materials endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from copilot import __version__
from copilot.config import Settings
from copilot.store.db import connect
from copilot.store.tools import lookup_material


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application; settings may be injected for tests."""
    resolved = settings if settings is not None else Settings()
    app = FastAPI(title="Legacy-Data RAG Copilot", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/materials/{matnr}")
    def get_material(matnr: str) -> dict[str, Any]:
        conn = connect(resolved.database_path, read_only=True)
        try:
            material = lookup_material(conn, matnr)
        finally:
            conn.close()
        if material is None:
            raise HTTPException(status_code=404, detail="material not found")
        return material

    return app
