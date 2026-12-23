"""Tests for native tool-calling support in the provider client."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from copilot.config import Settings
from copilot.llm.client import ChatResult, LLMClient, ProviderError, ToolCall


def _tool_payload(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-tool",
        "model": "deepseek-v4.1-flash",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 4,
            "total_tokens": 24,
            "cost": 0.0005,
            "opencode": {"allowance": 0.25},
        },
    }


def test_chat_sends_tools_and_tool_choice_only_when_provided(
    settings: Settings,
) -> None:
    bodies: list[dict[str, Any]] = []
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_materials",
                "description": "lookup",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_tool_payload(content="OK"))

    with LLMClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        messages = [{"role": "user", "content": "hi"}]
        client.chat(messages)
        client.chat(messages, tools=tools, tool_choice="auto")

    assert "tools" not in bodies[0]
    assert "tool_choice" not in bodies[0]
    assert bodies[1]["tools"] == tools
    assert bodies[1]["tool_choice"] == "auto"


def test_chat_parses_tool_calls_with_null_content(settings: Settings) -> None:
    raw_tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "lookup_materials",
                "arguments": '{"matnr":"0000000042"}',
            },
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "aggregate_stock", "arguments": "{}"},
        },
    ]
    payload = _tool_payload(content=None, tool_calls=raw_tool_calls)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with LLMClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        result = client.chat(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "lookup_materials"}}],
        )

    assert isinstance(result, ChatResult)
    assert result.text == ""
    assert result.tool_calls == [
        ToolCall(
            id="call_1",
            name="lookup_materials",
            arguments='{"matnr":"0000000042"}',
        ),
        ToolCall(id="call_2", name="aggregate_stock", arguments="{}"),
    ]
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 4
    assert result.total_tokens == 24
    assert result.cost == pytest.approx(0.0005)
    assert result.allowance == pytest.approx(0.25)
    assert result.raw_message == payload["choices"][0]["message"]


def test_chat_without_tool_calls_keeps_tool_calls_none(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_tool_payload(content="plain text"))

    with LLMClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        result = client.chat([{"role": "user", "content": "hi"}])

    assert result.text == "plain text"
    assert result.tool_calls is None


def test_chat_accepts_string_content_alongside_tool_calls(settings: Settings) -> None:
    payload = _tool_payload(
        content="Let me check.",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup_materials", "arguments": "{}"},
            }
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with LLMClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        result = client.chat([{"role": "user", "content": "hi"}])

    assert result.text == "Let me check."
    assert result.tool_calls is not None
    assert len(result.tool_calls) == 1


@pytest.mark.parametrize(
    "tool_calls",
    [
        pytest.param([{"function": {"name": "x", "arguments": "{}"}}], id="missing-id"),
        pytest.param(
            [{"id": "c1", "function": {"arguments": "{}"}}],
            id="missing-name",
        ),
        pytest.param(
            [{"id": "c1", "function": {"name": "x", "arguments": {}}}],
            id="non-string-arguments",
        ),
        pytest.param("not-a-list", id="not-a-list"),
    ],
)
def test_chat_rejects_malformed_tool_calls(
    settings: Settings,
    tool_calls: Any,
) -> None:
    payload = _tool_payload(content=None, tool_calls=tool_calls)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with LLMClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        with pytest.raises(ProviderError) as exc_info:
            client.chat([{"role": "user", "content": "hi"}])

    assert exc_info.value.error_type == "invalid_response"


def test_chat_keeps_rejecting_null_content_without_tool_calls(
    settings: Settings,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_tool_payload(content=None))

    with LLMClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        with pytest.raises(ProviderError) as exc_info:
            client.chat([{"role": "user", "content": "hi"}])

    assert exc_info.value.error_type == "invalid_response"
