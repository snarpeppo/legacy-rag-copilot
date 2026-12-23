"""Tests for application settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from copilot.config import Settings


def test_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.opencode_api_key == ""
    assert settings.chat_url == "https://opencode.ai/zen/go/v1/chat/completions"
    assert (
        settings.embeddings_url
        == "https://opencode.ai/inference/go/openai/v1/embeddings"
    )
    assert settings.usage_url == "https://opencode.ai/zen/go/v1/usage"
    assert settings.opencode_model == "deepseek-v4.1-flash"
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.user_agent == "gb-capstone/0.1"
    assert settings.data_dir == Path("data")
    assert settings.database_path == Path("data/copilot.sqlite3")
    assert settings.request_timeout_s == 30.0


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENCODE_API_KEY", "from-env")
    monkeypatch.setenv("CHAT_URL", "https://env.test/chat")
    monkeypatch.setenv("EMBEDDINGS_URL", "https://env.test/embeddings")
    monkeypatch.setenv("USAGE_URL", "https://env.test/usage")
    monkeypatch.setenv("OPENCODE_MODEL", "env-model")
    monkeypatch.setenv("EMBEDDING_MODEL", "env-embedding-model")
    monkeypatch.setenv("USER_AGENT", "env-agent/1.0")
    monkeypatch.setenv("DATA_DIR", "tmp/data")
    monkeypatch.setenv("DATABASE_PATH", "tmp/env.sqlite3")
    monkeypatch.setenv("REQUEST_TIMEOUT_S", "7.5")

    settings = Settings(_env_file=None)

    assert settings.opencode_api_key == "from-env"
    assert settings.chat_url == "https://env.test/chat"
    assert settings.embeddings_url == "https://env.test/embeddings"
    assert settings.usage_url == "https://env.test/usage"
    assert settings.opencode_model == "env-model"
    assert settings.embedding_model == "env-embedding-model"
    assert settings.user_agent == "env-agent/1.0"
    assert settings.data_dir == Path("tmp/data")
    assert settings.database_path == Path("tmp/env.sqlite3")
    assert settings.request_timeout_s == 7.5


def test_dotenv_file_is_loaded(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            [
                "OPENCODE_API_KEY=from-dotenv",
                "CHAT_URL=https://dotenv.test/chat",
                "EMBEDDINGS_URL=https://dotenv.test/embeddings",
                "USAGE_URL=https://dotenv.test/usage",
                "OPENCODE_MODEL=dotenv-model",
                "EMBEDDING_MODEL=dotenv-embedding-model",
                "USER_AGENT=dotenv-agent/1.0",
                "DATABASE_PATH=from/dotenv.sqlite3",
                "REQUEST_TIMEOUT_S=12.5",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=dotenv)

    assert settings.opencode_api_key == "from-dotenv"
    assert settings.chat_url == "https://dotenv.test/chat"
    assert settings.embeddings_url == "https://dotenv.test/embeddings"
    assert settings.usage_url == "https://dotenv.test/usage"
    assert settings.opencode_model == "dotenv-model"
    assert settings.embedding_model == "dotenv-embedding-model"
    assert settings.user_agent == "dotenv-agent/1.0"
    assert settings.database_path == Path("from/dotenv.sqlite3")
    assert settings.request_timeout_s == 12.5


def test_require_api_key_returns_trimmed_key() -> None:
    settings = Settings(_env_file=None, opencode_api_key="  secret-value  ")

    assert settings.require_api_key() == "secret-value"


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_require_api_key_rejects_missing_key(value: str) -> None:
    settings = Settings(_env_file=None, opencode_api_key=value)

    with pytest.raises(ValueError, match="OPENCODE_API_KEY"):
        settings.require_api_key()
