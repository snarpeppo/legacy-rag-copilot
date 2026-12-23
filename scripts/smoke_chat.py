#!/usr/bin/env python3
"""One-shot live smoke check for chat, cost telemetry, and usage meters.

Requires OPENCODE_API_KEY (environment or .env). Makes real API calls and
never prints the API key.
"""

from __future__ import annotations

import json
import sys

from copilot.config import Settings
from copilot.llm.client import LLMClient


def main() -> int:
    settings = Settings()
    api_key = settings.opencode_api_key.strip()
    try:
        with LLMClient(settings) as client:
            result = client.chat(
                [{"role": "user", "content": "Reply with exactly: OK"}],
                max_tokens=10,
            )
            usage = client.get_usage()
    except Exception as exc:  # noqa: BLE001 - smoke script reports any failure
        message = f"{type(exc).__name__}: {exc}"
        if api_key:
            message = message.replace(api_key, "[REDACTED]")
        print(json.dumps({"error": message}, separators=(",", ":")), file=sys.stderr)
        return 1

    summary = {
        "model": result.model,
        "text": result.text,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "cost": result.cost,
        "allowance": result.allowance,
        "latency_ms": result.latency_ms,
        "usage": usage,
    }
    print(json.dumps(summary, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
