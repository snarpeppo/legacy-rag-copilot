"""Tests for the CLI ask and usage subcommands without network access."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import copilot.cli as cli
from copilot.cli import main
from copilot.llm.client import ChatResult
from copilot.store.db import connect


def _chat_result(text: str) -> ChatResult:
    return ChatResult(
        text=text,
        model="fake-model",
        prompt_tokens=7,
        completion_tokens=3,
        total_tokens=10,
        cost=0.001,
        allowance=0.1,
        latency_ms=1.0,
        raw_usage={},
    )


class FakeLLMClient:
    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.session_id = "cli-session"
        self.closed = False

    def __enter__(self) -> FakeLLMClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return _chat_result(
            json.dumps(
                {
                    "answer": "No dataset evidence available.",
                    "citations": [],
                    "abstained": True,
                }
            )
        )

    def get_usage(self) -> dict[str, Any]:
        return {"rolling": {"requests": 2}, "weekly": {"requests": 5}}


def test_cli_ask_runs_agent_and_prints_public_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli.sqlite3"
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(cli, "LLMClient", FakeLLMClient)

    exit_code = main(["ask", "What is the procedure?"])

    assert exit_code == 0
    captured = capsys.readouterr()
    out_lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(out_lines) == 1
    payload = json.loads(out_lines[0])
    assert list(payload) == ["answer", "citations", "abstained", "trace_id", "metrics"]
    assert payload["answer"] == "No dataset evidence available."
    assert payload["citations"] == []
    assert payload["abstained"] is True
    assert len(payload["trace_id"]) == 12
    assert payload["metrics"]["tool_rounds"] == 0
    assert payload["metrics"]["llm_calls"] == 1
    assert payload["metrics"]["total_tokens"] == 10
    assert payload["metrics"]["cost"] == pytest.approx(0.001)

    log_lines = [line for line in captured.err.splitlines() if line.strip()]
    log = json.loads(log_lines[-1])
    assert log["event"] == "answer"
    assert log["trace_id"] == payload["trace_id"]
    assert log["abstained"] is True

    conn = connect(db_path, read_only=True)
    try:
        row = conn.execute("SELECT note, session_id, total_tokens FROM llm_calls").fetchone()
    finally:
        conn.close()
    assert row["note"] == payload["trace_id"]
    assert row["session_id"] == "cli-session"
    assert row["total_tokens"] == 10


def test_cli_ask_fails_cleanly_without_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "cli.sqlite3"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))

    exit_code = main(["ask", "Any question"])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "OPENCODE_API_KEY" in captured.err


def test_cli_usage_prints_usage_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "cli.sqlite3"))
    monkeypatch.setattr(cli, "LLMClient", FakeLLMClient)

    exit_code = main(["usage"])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out.strip()) == {
        "rolling": {"requests": 2},
        "weekly": {"requests": 5},
    }
    assert captured.err == ""
