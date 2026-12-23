"""Tool-calling agent loop with citation validation, repair, and trace logging."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from copilot.llm.client import ChatResult
from copilot.llm.prompts import answer_prompt
from copilot.store.retrieval import RetrievalError
from copilot.store.tools import (
    TOOL_SCHEMAS,
    aggregate_stock_tool,
    lookup_materials,
    search_docs_tool,
)

MAX_QUESTION_CHARS = 1000
FALLBACK_ANSWER = "I could not produce a validated, evidence-backed answer."
TOOL_BUDGET_NOTE = (
    "Tool budget exhausted — give your final JSON answer from the evidence you "
    "have, or abstain."
)

_FENCE_RE = re.compile(
    r"^```(?:json)?[ \t]*\r?\n?(.*?)\r?\n?```$",
    re.DOTALL | re.IGNORECASE,
)


class FinalAnswer(BaseModel):
    """Strict contract for the model's final JSON reply."""

    model_config = ConfigDict(strict=True, extra="ignore")

    answer: str
    citations: list[str]
    abstained: bool


@dataclass(frozen=True)
class AgentResult:
    """Validated agent outcome plus telemetry and trace details."""

    answer: str
    citations: list[str]
    abstained: bool
    trace_id: str
    tool_rounds: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float | None
    allowance: float | None
    latency_ms: float
    tool_events: list[dict[str, Any]]
    valid: bool
    notes: list[str]

    def public_dict(self) -> dict[str, Any]:
        """Return the stable API/CLI payload shape."""
        return {
            "answer": self.answer,
            "citations": list(self.citations),
            "abstained": self.abstained,
            "trace_id": self.trace_id,
            "metrics": {
                "tool_rounds": self.tool_rounds,
                "llm_calls": self.llm_calls,
                "total_tokens": self.total_tokens,
                "cost": self.cost,
                "latency_ms": self.latency_ms,
            },
        }


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match is not None:
        return match.group(1).strip()
    return stripped


def _validate_final(
    text: str,
    observed_citations: set[str],
) -> tuple[FinalAnswer | None, str | None]:
    """Parse and validate a candidate final reply; return (answer, reason)."""
    cleaned = _strip_code_fence(text)
    if not cleaned:
        return None, "reply was empty"

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"reply was not valid JSON ({exc.msg})"
    if not isinstance(data, dict):
        return None, "reply must be a single JSON object"

    try:
        parsed = FinalAnswer.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        location = ".".join(str(part) for part in first.get("loc", ())) or "reply"
        message = first.get("msg", "invalid value")
        return None, f"reply did not match the required JSON contract ({location}: {message})"

    if not parsed.answer.strip():
        return None, "answer must not be empty"
    if parsed.abstained:
        if parsed.citations:
            return None, "abstained replies must have an empty citations list"
    else:
        if not parsed.citations:
            return None, "non-abstained replies require at least one citation"
        unknown = [c for c in parsed.citations if c not in observed_citations]
        if unknown:
            listed = ", ".join(repr(c) for c in unknown)
            return None, f"citations were not returned by any tool: {listed}"
    return parsed, None


def _citations_from_tool_result(result: dict[str, Any]) -> set[str]:
    found: set[str] = set()
    citations = result.get("citations")
    if isinstance(citations, list):
        found.update(item for item in citations if isinstance(item, str))
    single = result.get("citation")
    if isinstance(single, str):
        found.add(single)
    return found


def _execute_tool(
    conn: sqlite3.Connection,
    embedder: Any,
    name: str,
    raw_arguments: str,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Run one tool call; return (result, parsed_arguments, error)."""
    try:
        parsed = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError) as exc:
        message = "tool arguments were not valid JSON"
        if isinstance(exc, json.JSONDecodeError):
            message = f"tool arguments were not valid JSON ({exc.msg})"
        return {"error": message}, {}, message
    if not isinstance(parsed, dict):
        message = "tool arguments must be a JSON object"
        return {"error": message}, {}, message

    try:
        if name == "lookup_materials":
            result = lookup_materials(conn, **parsed)
        elif name == "aggregate_stock":
            result = aggregate_stock_tool(conn, **parsed)
        elif name == "search_docs":
            if not callable(getattr(embedder, "embed", None)):
                raise ValueError("search_docs requires an embedder")
            result = search_docs_tool(conn, embedder, **parsed)
        else:
            message = f"unknown tool: {name}"
            return {"error": message}, parsed, message
    except (ValueError, TypeError, RetrievalError) as exc:
        message = str(exc) or type(exc).__name__
        return {"error": message}, parsed, message
    return result, parsed, None


def _assistant_tool_calls(calls: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": call.arguments},
        }
        for call in calls
    ]


def _record_trace(
    conn: sqlite3.Connection,
    *,
    result: AgentResult,
    session_id: str,
    model: str,
) -> None:
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with conn:
        conn.execute(
            "INSERT INTO llm_calls ("
            "created_at, session_id, model, prompt_tokens, completion_tokens, "
            "total_tokens, cost, allowance, latency_ms, tool_calls, note"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                created_at,
                session_id,
                model,
                result.prompt_tokens,
                result.completion_tokens,
                result.total_tokens,
                result.cost,
                result.allowance,
                result.latency_ms,
                json.dumps(result.tool_events, separators=(",", ":")),
                result.trace_id,
            ),
        )


def _emit_log(result: AgentResult) -> None:
    payload = {
        "event": "answer",
        "trace_id": result.trace_id,
        "abstained": result.abstained,
        "tool_rounds": result.tool_rounds,
        "llm_calls": result.llm_calls,
        "total_tokens": result.total_tokens,
        "cost": result.cost,
        "latency_ms": result.latency_ms,
    }
    print(json.dumps(payload, separators=(",", ":")), file=sys.stderr)


def answer(
    question: str,
    *,
    conn: sqlite3.Connection,
    client: Any,
    embedder: Any | None = None,
    max_rounds: int = 2,
) -> AgentResult:
    """Answer a question with tool calls, validated citations, and abstention."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be empty")
    cleaned_question = question.strip()
    if len(cleaned_question) > MAX_QUESTION_CHARS:
        raise ValueError(f"question must be at most {MAX_QUESTION_CHARS} characters")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 0:
        raise ValueError("max_rounds must be a non-negative integer")

    started = time.perf_counter()
    trace_id = uuid.uuid4().hex[:12]
    active_embedder = embedder if embedder is not None else client
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": answer_prompt()},
        {"role": "user", "content": cleaned_question},
    ]

    tool_rounds = 0
    llm_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    costs: list[float] = []
    allowances: list[float] = []
    tool_events: list[dict[str, Any]] = []
    observed_citations: set[str] = set()
    notes: list[str] = []
    model_name = ""

    def record_response(response: ChatResult) -> None:
        nonlocal llm_calls, prompt_tokens, completion_tokens, total_tokens, model_name
        llm_calls += 1
        prompt_tokens += int(getattr(response, "prompt_tokens", 0) or 0)
        completion_tokens += int(getattr(response, "completion_tokens", 0) or 0)
        total_tokens += int(getattr(response, "total_tokens", 0) or 0)
        cost = getattr(response, "cost", None)
        if cost is not None:
            costs.append(float(cost))
        allowance = getattr(response, "allowance", None)
        if allowance is not None:
            allowances.append(float(allowance))
        response_model = getattr(response, "model", None)
        if isinstance(response_model, str) and response_model:
            model_name = response_model

    repair_used = False
    budget_exhausted = False
    final: FinalAnswer | None = None
    valid = False

    while True:
        offer_tools = not budget_exhausted
        if offer_tools:
            response = client.chat(messages, tools=TOOL_SCHEMAS)
        else:
            response = client.chat(messages)
        record_response(response)
        tool_calls = getattr(response, "tool_calls", None)
        response_text = getattr(response, "text", "")
        if not isinstance(response_text, str):
            response_text = ""

        if tool_calls:
            if budget_exhausted:
                # Model returned tool calls even though no tools were offered.
                candidate = response_text
            elif tool_rounds >= max_rounds:
                budget_exhausted = True
                notes.append("tool budget exhausted; skipped tool round")
                messages.append({"role": "user", "content": TOOL_BUDGET_NOTE})
                continue
            else:
                tool_rounds += 1
                messages.append(
                    {
                        "role": "assistant",
                        "content": response_text or None,
                        "tool_calls": _assistant_tool_calls(tool_calls),
                    }
                )
                for call in tool_calls:
                    result, parsed_arguments, error = _execute_tool(
                        conn, active_embedder, call.name, call.arguments
                    )
                    event: dict[str, Any] = {
                        "round": tool_rounds,
                        "name": call.name,
                        "arguments": parsed_arguments,
                    }
                    if error is not None:
                        event["error"] = error
                    tool_events.append(event)
                    if error is None:
                        observed_citations.update(
                            _citations_from_tool_result(result)
                        )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": json.dumps(
                                result,
                                separators=(",", ":"),
                                ensure_ascii=False,
                                default=str,
                            ),
                        }
                    )
                continue
        else:
            candidate = response_text

        parsed, reason = _validate_final(candidate, observed_citations)
        if parsed is not None:
            final = parsed
            valid = True
            break

        rejection = reason or "reply was invalid"
        if not repair_used:
            repair_used = True
            notes.append(f"repair requested: {rejection}")
            messages.append({"role": "assistant", "content": candidate})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your reply was rejected: {rejection}. "
                        "Reply with ONLY the valid JSON object."
                    ),
                }
            )
            continue

        notes.append(f"fallback abstention: {rejection}")
        final = FinalAnswer(answer=FALLBACK_ANSWER, citations=[], abstained=True)
        valid = False
        break

    assert final is not None
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    total_cost = float(sum(costs)) if costs else None
    total_allowance = float(sum(allowances)) if allowances else None

    result = AgentResult(
        answer=final.answer,
        citations=list(final.citations),
        abstained=final.abstained,
        trace_id=trace_id,
        tool_rounds=tool_rounds,
        llm_calls=llm_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost=total_cost,
        allowance=total_allowance,
        latency_ms=latency_ms,
        tool_events=tool_events,
        valid=valid,
        notes=notes,
    )

    raw_session = getattr(client, "session_id", None)
    session_id = (
        raw_session if isinstance(raw_session, str) and raw_session.strip() else trace_id
    )
    _record_trace(
        conn,
        result=result,
        session_id=session_id,
        model=model_name or "unknown",
    )
    _emit_log(result)
    return result
