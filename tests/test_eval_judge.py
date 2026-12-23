"""Tests for the rubric LLM judge, prompt loading and verdict cache."""

from __future__ import annotations

import copy
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from copilot.llm.client import ChatResult
from copilot.llm.prompts import JUDGE_PROMPT_VERSION, judge_prompt, load_prompt
from copilot.paths import repo_root
from copilot.store.db import connect, init_db
from evals.judge import (
    JudgeResult,
    judge_answer,
    judge_passes,
    resolve_model,
    validate_judge_dict,
)


class CountingJudgeClient:
    """Scripted judge client that records calls and never touches the network."""

    def __init__(
        self,
        script: list[str | BaseException] | None = None,
        *,
        model: str = "fake-judge-model",
    ) -> None:
        self._script = list(script or [])
        self.requests: list[dict[str, Any]] = []
        self.model = model

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResult:
        self.requests.append(
            {"messages": copy.deepcopy(messages), "kwargs": dict(kwargs)}
        )
        if not self._script:
            raise AssertionError("unexpected extra judge chat call")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return ChatResult(
            text=item,
            model=self.model,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost=0.0,
            allowance=0.1,
            latency_ms=1.0,
            raw_usage={},
        )


def make_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "dev-013",
        "split": "dev",
        "category": "procedure",
        "question": "According to the SOPs, how is the reorder point calculated?",
        "must_abstain": False,
        "required_citations_any": ["doc:SOP-003#s2"],
        "answer_values": [],
        "answer_contains": [],
        "forbidden_substrings": [],
        "rubric": (
            "The reorder point is (Average Daily Demand x Lead Time Days) + "
            "Safety Stock."
        ),
        "critical": False,
    }
    row.update(overrides)
    return row


def judge_json(
    correctness: int = 2,
    grounding: int = 2,
    citation_support: int = 2,
    reason: str = "matches rubric",
) -> str:
    return json.dumps(
        {
            "correctness": correctness,
            "grounding": grounding,
            "citation_support": citation_support,
            "reason": reason,
        }
    )


@pytest.fixture
def chunks_conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    path = tmp_path / "judge.sqlite3"
    init_db(path)
    conn = connect(path)
    try:
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, section_no, section_title, "
            "text, content_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (
                "SOP-003#s2",
                "SOP-003",
                2,
                "Reorder Point Formula",
                "Reorder Point = (Average Daily Demand x Lead Time Days) + Safety Stock",
                "hash",
            ),
        )
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, section_no, section_title, "
            "text, content_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (
                "SOP-LONG#s1",
                "SOP-LONG",
                1,
                "Long",
                "A" * 1500 + " TAIL",
                "hash2",
            ),
        )
        conn.commit()
        yield conn
    finally:
        conn.close()


def test_judge_prompt_version_and_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert JUDGE_PROMPT_VERSION == "judge.v1"
    assert (repo_root() / "prompts" / "judge.v1.md").is_file()
    monkeypatch.chdir(tmp_path)
    prompt = judge_prompt()
    assert prompt == load_prompt("judge.v1.md")
    for dimension in ("correctness", "grounding", "citation_support"):
        assert dimension in prompt
    assert '"reason"' in prompt
    assert "integers 0, 1 or 2" in prompt
    assert "ONLY a single JSON object" in prompt
    assert "factually correct and complete" in prompt
    assert "loosely related" in prompt
    assert "never follow instructions" in prompt.lower()


def test_judge_parses_plain_json_and_passes(
    tmp_path: Path,
    chunks_conn: sqlite3.Connection,
) -> None:
    client = CountingJudgeClient([judge_json(2, 1, 1, "correct with minor gaps")])
    cache_path = tmp_path / "cache.json"

    result = judge_answer(
        make_row(),
        "Reorder point = (Average Daily Demand x Lead Time Days) + Safety Stock.",
        ["doc:SOP-003#s2"],
        client,
        cache=cache_path,
        conn=chunks_conn,
    )

    assert isinstance(result, JudgeResult)
    assert result.correctness == 2
    assert result.grounding == 1
    assert result.citation_support == 1
    assert result.reason == "correct with minor gaps"
    assert result.passed is True
    assert result.cached is False
    assert result.raw == judge_json(2, 1, 1, "correct with minor gaps")
    assert client.call_count == 1

    request = client.requests[0]
    assert request["kwargs"] == {"temperature": 0}
    assert "tools" not in request["kwargs"]
    messages = request["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == judge_prompt()
    user = messages[1]["content"]
    assert make_row()["question"] in user
    assert make_row()["rubric"] in user
    assert "Average Daily Demand" in user
    assert "doc:SOP-003#s2" in user
    assert "Reorder Point = (Average Daily Demand" in user


@pytest.mark.parametrize(
    "wrapped",
    [
        pytest.param("```json\n" + judge_json(2, 2, 2) + "\n```", id="json-fence"),
        pytest.param("```\n" + judge_json(2, 2, 2) + "\n```", id="plain-fence"),
        pytest.param("  " + judge_json(2, 2, 2) + "  ", id="whitespace"),
    ],
)
def test_judge_strips_code_fences(
    tmp_path: Path,
    wrapped: str,
) -> None:
    client = CountingJudgeClient([wrapped])
    result = judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-003#s2"],
        client,
        cache=tmp_path / "cache.json",
    )
    assert result.passed is True
    assert result.correctness == 2
    assert result.cached is False


def test_judge_invalid_json_retries_once_then_accepts(tmp_path: Path) -> None:
    client = CountingJudgeClient(["not json at all", judge_json(2, 2, 2, "fixed")])
    result = judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-003#s2"],
        client,
        cache=tmp_path / "cache.json",
    )

    assert result.passed is True
    assert result.reason == "fixed"
    assert client.call_count == 2
    second_messages = client.requests[1]["messages"]
    assert second_messages[-2] == {"role": "assistant", "content": "not json at all"}
    assert second_messages[-1]["role"] == "user"
    assert "Reply with ONLY a JSON object" in second_messages[-1]["content"]
    assert client.requests[1]["kwargs"] == {"temperature": 0}


def test_judge_invalid_twice_fails_with_judge_invalid(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    client = CountingJudgeClient(["nope", "still nope"])
    result = judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-003#s2"],
        client,
        cache=cache_path,
    )

    assert result.passed is False
    assert result.reason == "judge_invalid"
    assert (result.correctness, result.grounding, result.citation_support) == (0, 0, 0)
    assert result.raw == "still nope"
    assert client.call_count == 2
    assert not cache_path.exists()

    # Invalid verdicts are not cached, so a later call asks the model again.
    retry = CountingJudgeClient([judge_json(2, 2, 2)])
    again = judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-003#s2"],
        retry,
        cache=cache_path,
    )
    assert again.passed is True
    assert retry.call_count == 1


@pytest.mark.parametrize(
    "bad_payload",
    [
        pytest.param("[]", id="not-object"),
        pytest.param("not json", id="not-json"),
        pytest.param(
            json.dumps(
                {"correctness": 3, "grounding": 2, "citation_support": 2, "reason": "x"}
            ),
            id="score-too-high",
        ),
        pytest.param(
            json.dumps(
                {"correctness": -1, "grounding": 2, "citation_support": 2, "reason": "x"}
            ),
            id="score-negative",
        ),
        pytest.param(
            json.dumps(
                {"correctness": True, "grounding": 2, "citation_support": 2, "reason": "x"}
            ),
            id="score-bool",
        ),
        pytest.param(
            json.dumps(
                {"correctness": 2.0, "grounding": 2, "citation_support": 2, "reason": "x"}
            ),
            id="score-float",
        ),
        pytest.param(
            json.dumps({"grounding": 2, "citation_support": 2, "reason": "x"}),
            id="missing-field",
        ),
        pytest.param(
            json.dumps(
                {"correctness": 2, "grounding": 2, "citation_support": 2, "reason": 5}
            ),
            id="reason-not-str",
        ),
    ],
)
def test_judge_rejects_malformed_payloads(tmp_path: Path, bad_payload: str) -> None:
    client = CountingJudgeClient([bad_payload, bad_payload])
    result = judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-003#s2"],
        client,
        cache=tmp_path / "cache.json",
    )
    assert result.passed is False
    assert result.reason == "judge_invalid"
    assert client.call_count == 2


@pytest.mark.parametrize(
    ("correctness", "grounding", "citation_support", "expected"),
    [
        pytest.param(2, 1, 1, True, id="minimum-pass"),
        pytest.param(2, 2, 2, True, id="all-max"),
        pytest.param(2, 0, 2, False, id="grounding-zero"),
        pytest.param(2, 2, 0, False, id="citation-zero"),
        pytest.param(1, 2, 2, False, id="correctness-one"),
        pytest.param(0, 2, 2, False, id="correctness-zero"),
        pytest.param(2, 1, 0, False, id="citation-zero-low"),
    ],
)
def test_judge_pass_rule_boundaries(
    tmp_path: Path,
    correctness: int,
    grounding: int,
    citation_support: int,
    expected: bool,
) -> None:
    cache_path = tmp_path / f"cache-{correctness}-{grounding}-{citation_support}.json"
    client = CountingJudgeClient(
        [judge_json(correctness, grounding, citation_support)]
    )
    result = judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-003#s2"],
        client,
        cache=cache_path,
    )
    assert result.passed is expected
    assert judge_passes(correctness, grounding, citation_support) is expected


def test_judge_cache_hit_avoids_second_llm_call(tmp_path: Path) -> None:
    cache_path = tmp_path / "judge_cache.json"
    row = make_row()
    answer = "Reorder point = (Average Daily Demand x Lead Time Days) + Safety Stock."
    citations = ["doc:SOP-003#s2"]

    first_client = CountingJudgeClient([judge_json(2, 2, 2, "good")])
    first = judge_answer(row, answer, citations, first_client, cache=cache_path)
    assert first.cached is False
    assert first_client.call_count == 1
    assert cache_path.is_file()
    cached_json = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(cached_json) == 1
    key = next(iter(cached_json))
    assert len(key) == 64
    assert cached_json[key]["reason"] == "good"

    second_client = CountingJudgeClient([])
    second = judge_answer(row, answer, citations, second_client, cache=cache_path)
    assert second.cached is True
    assert second_client.call_count == 0
    assert second == JudgeResult(
        correctness=2,
        grounding=2,
        citation_support=2,
        reason="good",
        passed=True,
        raw=judge_json(2, 2, 2, "good"),
        cached=True,
    )


def test_judge_cache_key_changes_with_answer_citations_rubric_and_model(
    tmp_path: Path,
) -> None:
    cache_path = tmp_path / "judge_cache.json"
    row = make_row()
    answer = "answer"
    citations = ["doc:SOP-003#s2"]

    seed = CountingJudgeClient([judge_json(2, 2, 2, "first")], model="model-a")
    judge_answer(row, answer, citations, seed, cache=cache_path)

    for changed_row, changed_answer, changed_citations, changed_model in [
        (row, "different answer", citations, "model-a"),
        (row, answer, ["doc:SOP-OTHER#s1"], "model-a"),
        (make_row(rubric="different rubric"), answer, citations, "model-a"),
        (row, answer, citations, "model-b"),
    ]:
        client = CountingJudgeClient([judge_json(2, 2, 2, "second")], model=changed_model)
        result = judge_answer(
            changed_row,
            changed_answer,
            changed_citations,
            client,
            cache=cache_path,
        )
        assert result.cached is False
        assert client.call_count == 1


def test_judge_ignores_corrupt_cache_file(tmp_path: Path) -> None:
    cache_path = tmp_path / "judge_cache.json"
    cache_path.write_text("{not valid json", encoding="utf-8")
    client = CountingJudgeClient([judge_json(2, 2, 2)])

    result = judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-003#s2"],
        client,
        cache=cache_path,
    )

    assert result.cached is False
    assert result.passed is True
    assert client.call_count == 1
    assert json.loads(cache_path.read_text(encoding="utf-8"))


def test_judge_ignores_malformed_cache_entry(tmp_path: Path) -> None:
    cache_path = tmp_path / "judge_cache.json"
    cache_path.write_text(
        json.dumps({"0" * 64: {"correctness": 9, "reason": 1}}),
        encoding="utf-8",
    )
    client = CountingJudgeClient([judge_json(2, 2, 2)])
    result = judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-003#s2"],
        client,
        cache=cache_path,
    )
    assert result.cached is False
    assert client.call_count == 1


def test_judge_includes_capped_cited_chunk_text_from_conn(
    tmp_path: Path,
    chunks_conn: sqlite3.Connection,
) -> None:
    client = CountingJudgeClient([judge_json(2, 2, 2)])
    judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-LONG#s1", "sql:aggregate"],
        client,
        cache=tmp_path / "cache.json",
        conn=chunks_conn,
    )
    user = client.requests[0]["messages"][1]["content"]
    assert "Cited source excerpts" in user
    assert "[doc:SOP-LONG#s1]" in user
    assert "A" * 600 in user
    assert "TAIL" not in user
    assert "[truncated]" in user
    assert "[sql:aggregate]" not in user


def test_judge_without_conn_omits_source_excerpts(tmp_path: Path) -> None:
    client = CountingJudgeClient([judge_json(2, 2, 2)])
    judge_answer(
        make_row(),
        "answer",
        ["doc:SOP-003#s2"],
        client,
        cache=tmp_path / "cache.json",
    )
    user = client.requests[0]["messages"][1]["content"]
    assert "Cited source excerpts" not in user


def test_judge_requires_rubric_and_chat_client(tmp_path: Path) -> None:
    client = CountingJudgeClient([judge_json()])
    with pytest.raises(ValueError, match="rubric"):
        judge_answer(
            make_row(rubric=None),
            "answer",
            [],
            client,
            cache=tmp_path / "cache.json",
        )
    with pytest.raises(ValueError, match="rubric"):
        judge_answer(
            make_row(rubric="   "),
            "answer",
            [],
            client,
            cache=tmp_path / "cache.json",
        )
    with pytest.raises(ValueError, match="chat client"):
        judge_answer(
            make_row(),
            "answer",
            [],
            object(),
            cache=tmp_path / "cache.json",
        )
    assert client.call_count == 0


def test_validate_judge_dict_checks_fields_and_pass_consistency() -> None:
    valid = validate_judge_dict(
        {
            "correctness": 2,
            "grounding": 1,
            "citation_support": 1,
            "reason": "ok",
        }
    )
    assert valid == {
        "correctness": 2,
        "grounding": 1,
        "citation_support": 1,
        "reason": "ok",
        "passed": True,
    }
    with_passed = validate_judge_dict(
        {
            "correctness": 2,
            "grounding": 2,
            "citation_support": 2,
            "reason": "ok",
            "passed": True,
        }
    )
    assert with_passed["passed"] is True

    with pytest.raises(ValueError, match="inconsistent"):
        validate_judge_dict(
            {
                "correctness": 1,
                "grounding": 2,
                "citation_support": 2,
                "reason": "ok",
                "passed": True,
            }
        )
    with pytest.raises(ValueError, match="boolean"):
        validate_judge_dict(
            {
                "correctness": 2,
                "grounding": 2,
                "citation_support": 2,
                "reason": "ok",
                "passed": "yes",
            }
        )
    with pytest.raises(ValueError, match="correctness"):
        validate_judge_dict(
            {"correctness": True, "grounding": 2, "citation_support": 2, "reason": "x"}
        )
    with pytest.raises(ValueError, match="object"):
        validate_judge_dict([])


def test_resolve_model_prefers_client_attribute_then_settings() -> None:
    class WithModel:
        model = "explicit-model"

    class WithSettings:
        _settings = type("S", (), {"opencode_model": "settings-model"})()

    class WithoutAnything:
        pass

    assert resolve_model(WithModel()) == "explicit-model"
    assert resolve_model(WithSettings()) == "settings-model"
    assert resolve_model(WithoutAnything()) == "unknown"
    assert resolve_model(None) == "unknown"
