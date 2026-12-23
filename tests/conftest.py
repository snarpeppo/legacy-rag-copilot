"""Shared test configuration and environment isolation."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from copilot.config import Settings

_SETTINGS_ENV_VARS = (
    "OPENCODE_API_KEY",
    "CHAT_URL",
    "EMBEDDINGS_URL",
    "USAGE_URL",
    "OPENCODE_MODEL",
    "EMBEDDING_MODEL",
    "USER_AGENT",
    "DATA_DIR",
    "DATABASE_PATH",
    "REQUEST_TIMEOUT_S",
)


@pytest.fixture(autouse=True)
def _isolate_settings_env(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Keep host settings out of unit tests, but let live tests see the real key."""
    if request.node.get_closest_marker("live") is not None:
        yield
        return
    for name in _SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture
def settings() -> Settings:
    """Deterministic test settings that never read a developer .env file."""
    return Settings(
        _env_file=None,
        opencode_api_key="test-key",
        chat_url="https://provider.test/v1/chat/completions",
        embeddings_url="https://provider.test/v1/embeddings",
        usage_url="https://provider.test/v1/usage",
        request_timeout_s=5.0,
    )
