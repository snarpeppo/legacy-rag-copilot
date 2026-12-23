"""Tests for the provider client using an in-process mock transport."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from copilot.config import Settings
from copilot.llm.client import ChatResult, LLMClient, ProviderError


def chat_payload(text: str = "OK") -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "model": "deepseek-v4.1-flash",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                    "reasoning_content": "brief internal reasoning",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 2,
            "total_tokens": 14,
            "cost": 0.000123,
            "opencode": {
                "billing_source": "subscription",
                "list_cost": 0.0002,
                "allowance": 0.5,
            },
        },
    }


@pytest.fixture
def client_factory(
    settings: Settings,
) -> Iterator[Callable[..., tuple[LLMClient, list[float]]]]:
    """Build clients backed by MockTransport and a non-blocking sleep recorder."""
    created: list[LLMClient] = []

    def factory(
        handler: Callable[[httpx.Request], httpx.Response],
        *,
        client_settings: Settings | None = None,
        **kwargs: Any,
    ) -> tuple[LLMClient, list[float]]:
        sleeps: list[float] = []
        client = LLMClient(
            client_settings or settings,
            transport=httpx.MockTransport(handler),
            sleep=sleeps.append,
            **kwargs,
        )
        created.append(client)
        return client, sleeps

    yield factory
    for client in created:
        client.close()


def test_chat_success_parses_response_headers_and_body(settings: Settings) -> None:
    requests: list[httpx.Request] = []
    payload = chat_payload()

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=payload)

    sleeps: list[float] = []
    with LLMClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
    ) as client:
        messages = [{"role": "user", "content": "Reply with exactly: OK"}]
        result = client.chat(messages, temperature=0.2, max_tokens=10)

    assert isinstance(result, ChatResult)
    assert result.text == "OK"
    assert result.model == "deepseek-v4.1-flash"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 2
    assert result.total_tokens == 14
    assert result.cost == pytest.approx(0.000123)
    assert result.allowance == pytest.approx(0.5)
    assert result.latency_ms >= 0
    assert result.raw_usage == payload["usage"]
    assert sleeps == []

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == settings.chat_url
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["user-agent"] == "gb-capstone/0.1"
    assert request.headers["x-opencode-session"] == client.session_id
    assert len(client.session_id) == 32
    assert json.loads(request.content) == {
        "model": "deepseek-v4.1-flash",
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 10,
    }


def test_chat_omits_max_tokens_when_not_provided(settings: Settings) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=chat_payload())

    with LLMClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        client.chat([{"role": "user", "content": "hi"}], model="override-model")

    assert bodies == [
        {
            "model": "override-model",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
        }
    ]


def test_session_id_is_stable_across_calls(client_factory: Any) -> None:
    sessions: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sessions.append(request.headers["x-opencode-session"])
        return httpx.Response(200, json=chat_payload())

    client, sleeps = client_factory(handler)
    client.chat([{"role": "user", "content": "first"}])
    client.chat([{"role": "user", "content": "second"}])

    assert len(sessions) == 2
    assert sessions[0] == sessions[1] == client.session_id
    assert sleeps == []


def test_explicit_session_id_is_used(settings: Settings) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["x-opencode-session"])
        return httpx.Response(200, json=chat_payload())

    with LLMClient(
        settings,
        transport=httpx.MockTransport(handler),
        session_id="conversation-123",
        sleep=lambda _: None,
    ) as client:
        client.chat([{"role": "user", "content": "hi"}])

    assert client.session_id == "conversation-123"
    assert seen == ["conversation-123"]


@pytest.mark.parametrize("status_code", [429, 503])
def test_chat_retries_retryable_status_then_succeeds(
    client_factory: Any,
    status_code: int,
) -> None:
    requests: list[httpx.Request] = []
    responses = iter(
        [
            httpx.Response(
                status_code,
                json={"error": {"type": "TemporaryError", "message": "try again"}},
            ),
            httpx.Response(200, json=chat_payload()),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return next(responses)

    client, sleeps = client_factory(handler)
    result = client.chat([{"role": "user", "content": "hi"}])

    assert result.text == "OK"
    assert len(requests) == 2
    assert len(sleeps) == 1
    assert requests[0].headers["x-opencode-session"] == requests[1].headers[
        "x-opencode-session"
    ]


def test_chat_retries_timeout_then_succeeds(client_factory: Any) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("simulated timeout", request=request)
        return httpx.Response(200, json=chat_payload())

    client, sleeps = client_factory(handler)
    result = client.chat([{"role": "user", "content": "hi"}])

    assert result.text == "OK"
    assert attempts == 2
    assert len(sleeps) == 1


def test_chat_timeout_exhausted_raises_provider_error(client_factory: Any) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectTimeout("still timing out", request=request)

    client, sleeps = client_factory(handler)
    with pytest.raises(ProviderError) as exc_info:
        client.chat([{"role": "user", "content": "hi"}])

    assert attempts == 3
    assert len(sleeps) == 2
    assert exc_info.value.error_type == "timeout"
    assert exc_info.value.status_code is None


def test_chat_400_missing_session_raises_provider_error(client_factory: Any) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "MissingSessionID",
                    "message": "x-opencode-session header is required",
                },
            },
        )

    client, sleeps = client_factory(handler)
    with pytest.raises(ProviderError) as exc_info:
        client.chat([{"role": "user", "content": "hi"}])

    error = exc_info.value
    assert error.error_type == "MissingSessionID"
    assert error.status_code == 400
    assert "x-opencode-session header is required" in str(error)
    assert "MissingSessionID" in str(error)
    assert len(requests) == 1
    assert sleeps == []


def test_chat_retries_exhausted_raises_provider_error(client_factory: Any) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            503,
            json={
                "error": {
                    "type": "ServiceUnavailable",
                    "message": "upstream is busy",
                }
            },
        )

    client, sleeps = client_factory(handler)
    with pytest.raises(ProviderError) as exc_info:
        client.chat([{"role": "user", "content": "hi"}])

    assert exc_info.value.error_type == "ServiceUnavailable"
    assert exc_info.value.status_code == 503
    assert len(requests) == 3
    assert len(sleeps) == 2


def test_provider_error_redacts_api_key(client_factory: Any, settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={
                "error": {
                    "type": "ServerError",
                    "message": f"rejected credential {settings.opencode_api_key}",
                }
            },
        )

    client, _ = client_factory(handler, max_attempts=1)
    with pytest.raises(ProviderError) as exc_info:
        client.chat([{"role": "user", "content": "hi"}])

    assert settings.opencode_api_key not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_missing_api_key_raises_before_client_is_created() -> None:
    settings = Settings(_env_file=None, opencode_api_key="")

    with pytest.raises(ValueError, match="OPENCODE_API_KEY"):
        LLMClient(settings)


def test_injected_http_client_is_reused_and_left_open(settings: Settings) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=chat_payload())

    external = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        client = LLMClient(settings, http_client=external, sleep=lambda _: None)
        result = client.chat([{"role": "user", "content": "hi"}])
        client.close()

        assert result.text == "OK"
        assert len(requests) == 1
        assert not external.is_closed
    finally:
        external.close()


def test_embed_happy_path(client_factory: Any, settings: Settings) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2, 0.3]},
                    {"index": 1, "embedding": [0.4, -0.5, 0.6]},
                ],
                "model": settings.embedding_model,
            },
        )

    client, sleeps = client_factory(handler)
    vectors = client.embed(["alpha", "beta"])

    assert vectors == [[0.1, 0.2, 0.3], [0.4, -0.5, 0.6]]
    assert sleeps == []
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == settings.embeddings_url
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["user-agent"] == "gb-capstone/0.1"
    assert "x-opencode-session" not in request.headers
    assert json.loads(request.content) == {
        "model": "text-embedding-3-small",
        "input": ["alpha", "beta"],
    }


def test_embed_empty_input_returns_empty_without_request(client_factory: Any) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": []})

    client, _ = client_factory(handler)

    assert client.embed([]) == []
    assert requests == []


def test_embed_rejects_mismatched_vector_count(client_factory: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]},
        )

    client, _ = client_factory(handler)
    with pytest.raises(ProviderError) as exc_info:
        client.embed(["alpha", "beta"])

    assert exc_info.value.error_type == "invalid_response"


def test_get_usage_happy_path(client_factory: Any, settings: Settings) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "usage": {
                    "rolling": {"requests": 3},
                    "weekly": {"requests": 10},
                    "monthly": {"requests": 42},
                }
            },
        )

    client, sleeps = client_factory(handler)
    usage = client.get_usage()

    assert usage == {
        "rolling": {"requests": 3},
        "weekly": {"requests": 10},
        "monthly": {"requests": 42},
    }
    assert sleeps == []
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "GET"
    assert str(request.url) == settings.usage_url
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["user-agent"] == "gb-capstone/0.1"
    assert "x-opencode-session" not in request.headers
    assert request.content == b""
