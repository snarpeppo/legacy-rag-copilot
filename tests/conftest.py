"""Shared test configuration and environment isolation."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator

import pytest

from copilot.config import Settings


class FakeEmbedder:
    """Deterministic hashing bag-of-words embedder (64 dims), no network."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    @property
    def embedded_texts(self) -> int:
        return sum(len(call) for call in self.calls)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]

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
def fake_embedder() -> FakeEmbedder:
    """Fresh fake embedder with call tracking for each test."""
    return FakeEmbedder()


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
