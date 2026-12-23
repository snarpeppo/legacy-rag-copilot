"""Tests for the /ask API endpoint, trace persistence, and the static UI."""

from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import copilot.api as api_module
from copilot.api import create_app
from copilot.config import Settings
from copilot.llm.client import ChatResult, ProviderError, ToolCall
from copilot.store.db import connect, init_db

_MATERIAL = (
    "0000000042",
    "Hex bolt M8",
    "FASTENERS",
    "PCS",
    "ACTIVE",
    1234.56,
    45.0,
    "2026-03-15",
    "WERK01",
    "SUP-001",
)


def _result(
    text: str = "",
    *,
    tool_calls: list[ToolCall] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    cost: float | None = 0.001,
    allowance: float | None = 0.2,
) -> ChatResult:
    return ChatResult(
        text=text,
        model="fake-model",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost=cost,
        allowance=allowance,
        latency_ms=1.0,
        raw_usage={},
        tool_calls=tool_calls,
    )


class FakeClient:
    def __init__(self, replies: list[ChatResult | BaseException]) -> None:
        self._replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        self.session_id = "api-session"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.requests.append(
            {"messages": copy.deepcopy(messages), "tools": tools, "kwargs": kwargs}
        )
        item = self._replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def ask_env(tmp_path: Path) -> tuple[Path, Settings]:
    db_path = tmp_path / "ask.sqlite3"
    init_db(db_path)
    conn = connect(db_path)
    try:
        conn.execute(
            "INSERT INTO materials ("
            "matnr, description, family, uom, status, stock, cost, updated, "
            "location, supplier) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            _MATERIAL,
        )
        conn.commit()
    finally:
        conn.close()
    settings = Settings(_env_file=None, database_path=db_path)
    return db_path, settings


def test_post_ask_returns_public_payload_and_writes_trace(
    ask_env: tuple[Path, Settings],
) -> None:
    db_path, settings = ask_env
    fake = FakeClient(
        [
            _result(
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="lookup_materials",
                        arguments='{"matnr":"0000000042"}',
                    )
                ],
                prompt_tokens=10,
                completion_tokens=5,
                cost=0.001,
                allowance=0.2,
            ),
            _result(
                json.dumps(
                    {
                        "answer": "Hex bolt M8 has 1234.56 PCS in stock.",
                        "citations": ["sql:0000000042"],
                        "abstained": False,
                    }
                ),
                prompt_tokens=20,
                completion_tokens=10,
                cost=0.002,
                allowance=0.2,
            ),
        ]
    )

    with TestClient(create_app(settings, client=fake)) as client:
        response = client.post(
            "/ask",
            json={"question": "  What is the stock of 0000000042?  "},
        )

    assert response.status_code == 200
    payload = response.json()
    assert list(payload) == [
        "answer",
        "citations",
        "abstained",
        "trace_id",
        "metrics",
    ]
    assert payload["answer"] == "Hex bolt M8 has 1234.56 PCS in stock."
    assert payload["citations"] == ["sql:0000000042"]
    assert payload["abstained"] is False
    assert len(payload["trace_id"]) == 12
    metrics = payload["metrics"]
    assert list(metrics) == [
        "tool_rounds",
        "llm_calls",
        "total_tokens",
        "cost",
        "latency_ms",
    ]
    assert metrics["tool_rounds"] == 1
    assert metrics["llm_calls"] == 2
    assert metrics["total_tokens"] == 45
    assert metrics["cost"] == pytest.approx(0.003)
    assert metrics["latency_ms"] >= 0

    assert fake.requests[0]["messages"][1] == {
        "role": "user",
        "content": "What is the stock of 0000000042?",
    }

    conn = connect(db_path, read_only=True)
    try:
        rows = conn.execute("SELECT * FROM llm_calls").fetchall()
    finally:
        conn.close()
    assert len(rows) == 1
    row = rows[0]
    assert row["note"] == payload["trace_id"]
    assert row["session_id"] == "api-session"
    assert row["model"] == "fake-model"
    assert row["prompt_tokens"] == 30
    assert row["completion_tokens"] == 15
    assert row["total_tokens"] == 45
    assert row["cost"] == pytest.approx(0.003)
    assert row["allowance"] == pytest.approx(0.4)
    assert row["latency_ms"] == metrics["latency_ms"]
    assert json.loads(row["tool_calls"]) == [
        {
            "round": 1,
            "name": "lookup_materials",
            "arguments": {"matnr": "0000000042"},
        }
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 1001},
        {},
        {"question": 123},
    ],
)
def test_post_ask_rejects_invalid_questions(
    ask_env: tuple[Path, Settings],
    body: dict[str, Any],
) -> None:
    db_path, settings = ask_env
    fake = FakeClient([])

    with TestClient(create_app(settings, client=fake)) as client:
        response = client.post("/ask", json=body)

    assert response.status_code == 422
    assert fake.requests == []
    conn = connect(db_path, read_only=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0] == 0
    finally:
        conn.close()


def test_post_ask_provider_error_returns_500_with_detail(
    ask_env: tuple[Path, Settings],
) -> None:
    _, settings = ask_env
    fake = FakeClient([ProviderError("timeout", "upstream timed out")])

    with TestClient(create_app(settings, client=fake)) as client:
        response = client.post("/ask", json={"question": "What is the stock?"})

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "timeout" in detail
    assert "upstream timed out" in detail


def test_post_ask_builds_client_lazily_and_reports_missing_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "lazy.sqlite3"))
    app = create_app()

    with TestClient(app) as client:
        health = client.get("/health")
        response = client.post("/ask", json={"question": "What is the stock?"})

    assert health.status_code == 200
    assert response.status_code == 500
    assert "OPENCODE_API_KEY" in response.json()["detail"]


def test_get_index_serves_html_from_repo_root(
    ask_env: tuple[Path, Settings],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, settings = ask_env
    monkeypatch.chdir(tmp_path)
    fake = FakeClient([])

    with TestClient(create_app(settings, client=fake)) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert "Legacy-Data RAG Copilot" in html
    assert "<form" in html
    assert 'for="question"' in html
    assert 'id="question"' in html
    assert 'aria-live="polite"' in html
    assert "/ask" in html
    assert "Ask" in html
    assert "abstained" in html
    assert "http://" not in html
    assert "https://" not in html


def test_get_index_missing_file_returns_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_module, "web_dir", lambda: tmp_path / "missing-web")
    settings = Settings(_env_file=None, database_path=tmp_path / "missing.sqlite3")
    fake = FakeClient([])

    with TestClient(create_app(settings, client=fake)) as client:
        response = client.get("/")

    assert response.status_code == 404
    assert response.json() == {"detail": "web UI is not available"}


def test_post_ask_unknown_route_still_404(ask_env: tuple[Path, Settings]) -> None:
    _, settings = ask_env
    with TestClient(create_app(settings, client=FakeClient([]))) as client:
        assert client.get("/nope").status_code == 404
