"""FastAPI application exposing health, read-only materials, and the ask endpoint."""

from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from copilot import __version__
from copilot.config import Settings
from copilot.llm.agent import MAX_QUESTION_CHARS
from copilot.llm.agent import answer as answer_question
from copilot.llm.client import LLMClient, ProviderError
from copilot.paths import web_dir
from copilot.store.db import connect
from copilot.store.tools import lookup_material


class AskRequest(BaseModel):
    """Validated body for ``POST /ask``."""

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("question", mode="before")
    @classmethod
    def _strip_question(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


def create_app(
    settings: Settings | None = None,
    client: LLMClient | None = None,
) -> FastAPI:
    """Build the application; settings and client may be injected for tests."""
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

    @app.post("/ask")
    def ask(body: AskRequest) -> dict[str, Any]:
        active_client = client
        owns_client = False
        if active_client is None:
            try:
                active_client = LLMClient(resolved)
            except ValueError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            owns_client = True

        conn: sqlite3.Connection | None = None
        try:
            conn = connect(resolved.database_path)
            result = answer_question(body.question, conn=conn, client=active_client)
        except ProviderError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except sqlite3.Error as exc:
            raise HTTPException(
                status_code=500,
                detail=f"database error: {exc}",
            ) from exc
        finally:
            if conn is not None:
                conn.close()
            if owns_client and active_client is not None:
                active_client.close()
        return result.public_dict()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_path = web_dir() / "index.html"
        try:
            html = index_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise HTTPException(
                status_code=404,
                detail="web UI is not available",
            ) from exc
        return HTMLResponse(html)

    return app
