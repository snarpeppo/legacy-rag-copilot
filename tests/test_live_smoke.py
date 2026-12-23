"""Opt-in live smoke test; excluded from the default and CI test runs."""

from __future__ import annotations

import os

import pytest

from copilot.config import Settings
from copilot.llm.client import LLMClient

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.getenv("OPENCODE_API_KEY"),
        reason="OPENCODE_API_KEY is not set",
    ),
]


def test_live_chat_smoke() -> None:
    settings = Settings()
    with LLMClient(settings) as client:
        result = client.chat(
            [{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=10,
        )

    assert result.text.strip()
    assert result.total_tokens > 0
