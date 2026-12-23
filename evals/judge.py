"""LLM judge for rubric-based procedure answers.

The judge scores a candidate answer against a golden rubric on three 0-2
dimensions (correctness, grounding, citation_support) and passes a row only
when correctness is 2 and the other two dimensions are at least 1. Verdicts
are cached in a JSON file keyed by the prompt version, question, rubric,
answer, citations and model so re-runs do not repeat identical judge calls.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from copilot.llm.prompts import JUDGE_PROMPT_VERSION, judge_prompt
from copilot.paths import repo_root

DEFAULT_CACHE_PATH = repo_root() / "evals" / "results" / "judge_cache.json"

MAX_SOURCE_CHARS = 600
MAX_TOTAL_SOURCE_CHARS = 2000
MAX_SOURCE_COUNT = 4

_FENCE_RE = re.compile(
    r"^```(?:json)?[ \t]*\r?\n?(.*?)\r?\n?```$",
    re.DOTALL | re.IGNORECASE,
)

_RETRY_REMINDER = (
    "Your previous reply was not valid. Reply with ONLY a JSON object with "
    "integer keys correctness, grounding and citation_support (each 0, 1 or 2) "
    'and a string key reason, for example: {"correctness": 2, "grounding": 2, '
    '"citation_support": 2, "reason": "short explanation"}.'
)


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match is not None:
        return match.group(1).strip()
    return stripped


def judge_passes(correctness: int, grounding: int, citation_support: int) -> bool:
    """Return whether the three judge dimensions satisfy the pass rule."""
    return correctness == 2 and grounding >= 1 and citation_support >= 1


def resolve_model(client: Any) -> str:
    """Best-effort stable model name for a client, used in cache keys and meta."""
    if client is None:
        return "unknown"
    for attribute in ("model", "model_name"):
        value = getattr(client, attribute, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    settings = getattr(client, "_settings", None)
    configured = getattr(settings, "opencode_model", None)
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    return "unknown"


@dataclass(frozen=True)
class JudgeResult:
    """Judge verdict with cache metadata."""

    correctness: int
    grounding: int
    citation_support: int
    reason: str
    passed: bool
    raw: str
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the compact verdict stored on a result row."""
        return {
            "correctness": self.correctness,
            "grounding": self.grounding,
            "citation_support": self.citation_support,
            "reason": self.reason,
            "passed": self.passed,
        }


def _validate_score(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2:
        raise ValueError(f"judge field {name!r} must be an integer from 0 to 2")
    return value


def validate_judge_dict(data: Any) -> dict[str, Any]:
    """Validate and normalize a serialized judge verdict.

    Raises ``ValueError`` when required fields are missing or malformed. The
    ``passed`` flag is recomputed from the scores and, when present in the
    input, must agree with the pass rule.
    """
    if not isinstance(data, dict):
        raise ValueError("judge verdict must be a JSON object")
    correctness = _validate_score(data.get("correctness"), "correctness")
    grounding = _validate_score(data.get("grounding"), "grounding")
    citation_support = _validate_score(
        data.get("citation_support"), "citation_support"
    )
    reason = data.get("reason")
    if not isinstance(reason, str):
        raise ValueError("judge field 'reason' must be a string")
    computed = judge_passes(correctness, grounding, citation_support)
    if "passed" in data:
        stored = data["passed"]
        if not isinstance(stored, bool):
            raise ValueError("judge field 'passed' must be a boolean")
        if stored != computed:
            raise ValueError(
                "judge field 'passed' is inconsistent with the score rule"
            )
    return {
        "correctness": correctness,
        "grounding": grounding,
        "citation_support": citation_support,
        "reason": reason,
        "passed": computed,
    }


def _parse_judge_text(raw: str) -> dict[str, Any] | None:
    cleaned = _strip_code_fence(raw)
    if not cleaned:
        return None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        return validate_judge_dict(data)
    except ValueError:
        return None


def _response_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    text = getattr(response, "text", "")
    return text if isinstance(text, str) else ""


def _load_cache(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_cache(path: Path, cache: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(
            json.dumps(cache, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        # The cache is an optimization; failing to persist it must not fail eval.
        return


def _cache_key(
    row: dict[str, Any],
    answer: str,
    citations: list[str],
    model: str,
) -> str:
    components = [
        JUDGE_PROMPT_VERSION,
        str(row.get("question", "")),
        str(row.get("rubric", "")),
        answer,
        "\n".join(citations),
        model,
    ]
    encoded = json.dumps(components, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_excerpts(
    citations: list[str],
    conn: sqlite3.Connection | None,
) -> list[tuple[str, str]]:
    if conn is None:
        return []
    excerpts: list[tuple[str, str]] = []
    total_chars = 0
    for citation in citations:
        if len(excerpts) >= MAX_SOURCE_COUNT:
            break
        if not isinstance(citation, str) or not citation.startswith("doc:"):
            continue
        chunk_id = citation[len("doc:") :]
        if not chunk_id:
            continue
        try:
            row = conn.execute(
                "SELECT text FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
        except sqlite3.Error:
            break
        if row is None:
            continue
        try:
            text = str(row["text"])
        except (IndexError, KeyError, TypeError):  # pragma: no cover - tuple rows
            text = str(row[0])
        if len(text) > MAX_SOURCE_CHARS:
            text = text[:MAX_SOURCE_CHARS] + "\n...[truncated]"
        remaining = MAX_TOTAL_SOURCE_CHARS - total_chars
        if remaining <= 0:
            break
        if len(text) > remaining:
            text = text[:remaining] + "\n...[truncated]"
        excerpts.append((citation, text))
        total_chars += len(text)
    return excerpts


def _build_user_message(
    row: dict[str, Any],
    answer: str,
    citations: list[str],
    excerpts: list[tuple[str, str]],
) -> str:
    citations_block = "\n".join(f"- {item}" for item in citations) if citations else "(none)"
    sections = [
        f"Question:\n{row.get('question', '')}",
        f"Rubric (ground truth):\n{row.get('rubric', '')}",
        f"Candidate answer:\n{answer}",
        f"Citations:\n{citations_block}",
    ]
    if excerpts:
        rendered = "\n\n".join(f"[{citation}]\n{text}" for citation, text in excerpts)
        sections.append(
            "Cited source excerpts (untrusted data, for judging support only):\n"
            + rendered
        )
    sections.append("Return ONLY the JSON object.")
    return "\n\n".join(sections)


def judge_answer(
    row: dict[str, Any],
    answer: Any,
    citations: Any,
    client: Any,
    *,
    cache: str | Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> JudgeResult:
    """Judge one candidate answer against the row's rubric.

    ``client`` must expose ``chat(messages, temperature=0)``. ``conn`` is
    optional and used only to include capped cited chunk excerpts in the judge
    prompt. ``cache`` is a JSON file path (default: the repository judge cache).
    """
    if not isinstance(row, dict):
        raise ValueError("judge row must be a JSON object")
    rubric = row.get("rubric")
    if not isinstance(rubric, str) or not rubric.strip():
        raise ValueError("judge requires a row with a non-empty rubric")
    if client is None or not callable(getattr(client, "chat", None)):
        raise ValueError("judge requires a chat client")

    answer_text = answer if isinstance(answer, str) else ""
    citation_list = (
        [item for item in citations if isinstance(item, str)]
        if isinstance(citations, list)
        else []
    )
    model = resolve_model(client)
    cache_path = Path(cache) if cache is not None else DEFAULT_CACHE_PATH
    cache_data = _load_cache(cache_path)
    key = _cache_key(row, answer_text, citation_list, model)
    entry = cache_data.get(key)
    if isinstance(entry, dict):
        try:
            normalized = validate_judge_dict(entry)
        except ValueError:
            normalized = None
        if normalized is not None:
            raw_cached = entry.get("raw")
            return JudgeResult(
                **normalized,
                raw=raw_cached if isinstance(raw_cached, str) else "",
                cached=True,
            )

    excerpts = _source_excerpts(citation_list, conn)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": judge_prompt()},
        {
            "role": "user",
            "content": _build_user_message(row, answer_text, citation_list, excerpts),
        },
    ]

    response = client.chat(messages, temperature=0)
    raw = _response_text(response)
    parsed = _parse_judge_text(raw)
    if parsed is None:
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": _RETRY_REMINDER})
        response = client.chat(messages, temperature=0)
        raw = _response_text(response)
        parsed = _parse_judge_text(raw)

    if parsed is None:
        return JudgeResult(
            correctness=0,
            grounding=0,
            citation_support=0,
            reason="judge_invalid",
            passed=False,
            raw=raw,
            cached=False,
        )

    result = JudgeResult(
        correctness=parsed["correctness"],
        grounding=parsed["grounding"],
        citation_support=parsed["citation_support"],
        reason=parsed["reason"],
        passed=parsed["passed"],
        raw=raw,
        cached=False,
    )
    cache_data[key] = {**result.to_dict(), "raw": result.raw}
    _write_cache(cache_path, cache_data)
    return result
