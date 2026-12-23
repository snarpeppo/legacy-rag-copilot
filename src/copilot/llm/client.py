"""OpenAI-compatible client for OpenCode Go chat, embeddings, and usage."""

from __future__ import annotations

import random
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from copilot.config import Settings

_SESSION_HEADER = "x-opencode-session"


class ProviderError(RuntimeError):
    """A provider-side or transport failure with structured error details."""

    def __init__(
        self,
        error_type: str,
        message: str,
        *,
        status_code: int | None = None,
    ) -> None:
        self.error_type = error_type
        self.message = message
        self.status_code = status_code
        detail = f"{error_type}: {message}"
        if status_code is not None:
            detail += f" (HTTP {status_code})"
        super().__init__(detail)


@dataclass(frozen=True)
class ToolCall:
    """One assistant tool call parsed from a chat completion."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatResult:
    """Parsed chat completion plus usage and cost telemetry."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float | None
    allowance: float | None
    latency_ms: float
    raw_usage: dict[str, Any]
    tool_calls: list[ToolCall] | None = None
    raw_message: dict[str, Any] | None = None


def _parse_tool_calls(value: Any) -> list[ToolCall] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ProviderError(
            "invalid_response",
            "chat response tool_calls was not a list",
        )
    if not value:
        return None
    parsed: list[ToolCall] = []
    for item in value:
        if not isinstance(item, dict):
            raise ProviderError(
                "invalid_response",
                "chat response tool_call was not an object",
            )
        call_id = item.get("id")
        function = item.get("function")
        if not isinstance(call_id, str) or not call_id:
            raise ProviderError(
                "invalid_response",
                "chat response tool_call was missing an id",
            )
        if not isinstance(function, dict):
            raise ProviderError(
                "invalid_response",
                "chat response tool_call was missing a function object",
            )
        name = function.get("name")
        arguments = function.get("arguments")
        if not isinstance(name, str) or not name:
            raise ProviderError(
                "invalid_response",
                "chat response tool_call was missing a function name",
            )
        if not isinstance(arguments, str):
            raise ProviderError(
                "invalid_response",
                "chat response tool_call arguments was not a string",
            )
        parsed.append(ToolCall(id=call_id, name=name, arguments=arguments))
    return parsed


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class LLMClient:
    """Small retrying client for the OpenCode Go OpenAI-compatible endpoints."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        session_id: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 3,
        backoff_base_s: float = 0.25,
        backoff_max_s: float = 4.0,
    ) -> None:
        if http_client is not None and transport is not None:
            raise ValueError("pass either http_client or transport, not both")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if session_id is not None and not session_id.strip():
            raise ValueError("session_id must not be empty")

        self._settings = settings
        self._api_key = settings.require_api_key()
        self.session_id = session_id if session_id is not None else uuid.uuid4().hex
        self._sleep = sleep
        self._max_attempts = max_attempts
        self._backoff_base_s = max(0.0, backoff_base_s)
        self._backoff_max_s = max(0.0, backoff_max_s)
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(
            transport=transport,
            timeout=settings.request_timeout_s,
        )

    def close(self) -> None:
        """Close the underlying HTTP client if this instance created it."""
        if self._owns_http:
            self._http.close()

    @property
    def model(self) -> str:
        """Return the configured chat model name."""
        return self._settings.opencode_model

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> ChatResult:
        """Send a chat completion request and return text plus usage telemetry."""
        started = time.perf_counter()
        requested_model = model or self._settings.opencode_model
        body: dict[str, Any] = {
            "model": requested_model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

        headers = self._base_headers()
        headers[_SESSION_HEADER] = self.session_id
        payload = self._request_json(
            "POST",
            self._settings.chat_url,
            headers=headers,
            body=body,
            operation="chat",
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 3)

        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "invalid_response",
                "chat response did not contain choices[0].message.content",
            ) from exc
        if not isinstance(message, dict):
            raise ProviderError(
                "invalid_response",
                "chat response did not contain choices[0].message.content",
            )

        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        if "content" not in message and tool_calls is None:
            raise ProviderError(
                "invalid_response",
                "chat response did not contain choices[0].message.content",
            )
        content = message.get("content")
        if content is None and tool_calls is not None:
            text = ""
        elif isinstance(content, str):
            text = content
        else:
            raise ProviderError(
                "invalid_response",
                "chat response content was not a string",
            )

        usage_value = payload.get("usage")
        usage: dict[str, Any] = usage_value if isinstance(usage_value, dict) else {}
        opencode_value = usage.get("opencode")
        opencode: dict[str, Any] = (
            opencode_value if isinstance(opencode_value, dict) else {}
        )
        response_model = payload.get("model")

        prompt_tokens = _as_int(usage.get("prompt_tokens"))
        completion_tokens = _as_int(usage.get("completion_tokens"))
        total_tokens = _as_int(usage.get("total_tokens"))
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens

        return ChatResult(
            text=text,
            model=response_model
            if isinstance(response_model, str) and response_model
            else requested_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost=_optional_float(usage.get("cost")),
            allowance=_optional_float(opencode.get("allowance")),
            latency_ms=latency_ms,
            raw_usage=usage,
            tool_calls=tool_calls,
            raw_message=message,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Create embeddings for a batch of texts, preserving input order."""
        if not texts:
            return []

        payload = self._request_json(
            "POST",
            self._settings.embeddings_url,
            headers=self._base_headers(),
            body={"model": self._settings.embedding_model, "input": texts},
            operation="embeddings",
        )
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise ProviderError(
                "invalid_response",
                "embeddings response did not contain one vector per input",
            )

        vectors: list[list[float]] = []
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise ProviderError(
                    "invalid_response",
                    "embeddings response item was malformed",
                )
            try:
                vectors.append([float(component) for component in item["embedding"]])
            except (TypeError, ValueError) as exc:
                raise ProviderError(
                    "invalid_response",
                    "embeddings response contained a non-numeric value",
                ) from exc
        return vectors

    def get_usage(self) -> dict[str, Any]:
        """Return the current usage meters (rolling, weekly, monthly)."""
        payload = self._request_json(
            "GET",
            self._settings.usage_url,
            headers=self._base_headers(),
            operation="usage",
        )
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            raise ProviderError(
                "invalid_response",
                "usage response did not contain a usage object",
            )
        return usage

    def _base_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": self._settings.user_agent,
        }

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        operation: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self._http.request(
                    method,
                    url,
                    headers=headers,
                    json=body,
                    timeout=self._settings.request_timeout_s,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= self._max_attempts:
                    error_type = (
                        "timeout"
                        if isinstance(exc, httpx.TimeoutException)
                        else "transport_error"
                    )
                    raise ProviderError(
                        error_type,
                        f"{operation} request failed after {attempt} attempts "
                        f"({type(exc).__name__})",
                    ) from exc
                self._sleep(self._retry_delay(attempt))
                continue

            if response.is_success:
                return self._response_json(response, operation=operation)

            error = self._error_from_response(response)
            if not _is_retryable_status(response.status_code) or attempt >= self._max_attempts:
                raise error
            self._sleep(self._retry_delay(attempt))

    def _response_json(
        self,
        response: httpx.Response,
        *,
        operation: str,
    ) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(
                "invalid_response",
                f"{operation} response was not valid JSON",
                status_code=response.status_code,
            ) from exc
        if not isinstance(payload, dict):
            raise ProviderError(
                "invalid_response",
                f"{operation} response was not a JSON object",
                status_code=response.status_code,
            )
        return payload

    def _error_from_response(self, response: httpx.Response) -> ProviderError:
        status = response.status_code
        error_type = f"http_{status}"
        message = "request failed"
        try:
            payload: Any = response.json()
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            detail = payload.get("error")
            top_type = payload.get("type")
            if isinstance(detail, dict):
                detail_type = detail.get("type")
                if isinstance(detail_type, str) and detail_type:
                    error_type = detail_type
                detail_message = detail.get("message")
                if isinstance(detail_message, str) and detail_message.strip():
                    message = detail_message.strip()
            elif isinstance(detail, str) and detail.strip():
                message = detail.strip()
                if isinstance(top_type, str) and top_type and top_type != "error":
                    error_type = top_type
            else:
                if isinstance(top_type, str) and top_type and top_type != "error":
                    error_type = top_type
                top_message = payload.get("message")
                if isinstance(top_message, str) and top_message.strip():
                    message = top_message.strip()
        elif response.text.strip():
            message = response.text.strip()

        return ProviderError(
            self._redact(error_type),
            self._redact(message),
            status_code=status,
        )

    def _retry_delay(self, attempt: int) -> float:
        cap = min(self._backoff_max_s, self._backoff_base_s * (2 ** (attempt - 1)))
        return random.uniform(0.0, cap)

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "[REDACTED]")


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code <= 599
