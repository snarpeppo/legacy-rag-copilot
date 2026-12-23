"""Deterministic checks for golden evaluation rows.

Each golden row is a JSON object describing one evaluation question. The
checks here are deliberately deterministic and database-backed where needed:
they verify answer shape, abstention behavior, required and resolvable
citations, numeric answer values, required text fragments, and forbidden
tokens. The optional LLM judge lives in :mod:`evals.judge`.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

CHECK_NAMES: tuple[str, ...] = (
    "shape",
    "abstention",
    "required_citations",
    "citations_resolvable",
    "answer_values",
    "answer_contains",
    "forbidden",
)

# A standalone number token. Thousands separators and a decimal fraction are
# supported, e.g. 46,200,076.10, 40,738.6, 1,872 and 41.
#
# Boundaries:
# - not preceded by a letter/digit/underscore/dot/hyphen, so MAT-000123,
#   sql:0000000002, 3.14.15 and -5 are not matched as standalone numbers;
# - not followed by a letter/digit/underscore/hyphen;
# - a trailing dot or comma is allowed only when it is sentence punctuation
#   (not followed by a digit), so "the total is 1,872." still yields 1872.
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"(?P<number>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)"
    r"(?![A-Za-z0-9_-])"
    r"(?!\.[0-9])"
    r"(?!,[0-9])"
)


@dataclass(frozen=True)
class Check:
    """Result of one deterministic check."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class CheckReport:
    """All deterministic check results for one row."""

    results: list[Check]
    critical: bool = False

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.results)

    @property
    def failed_names(self) -> list[str]:
        return [check.name for check in self.results if not check.passed]

    @property
    def critical_failure(self) -> bool:
        return self.critical is True and not self.passed


def extract_numbers(text: str) -> list[float]:
    """Extract standalone numbers from answer text.

    Supports thousands separators and decimals while rejecting digits embedded
    in identifiers or alphanumeric tokens. Zero-padded integer tokens such as
    the material number ``0000000002`` are treated as identifiers, not as the
    number 2.
    """
    if not isinstance(text, str):
        return []
    numbers: list[float] = []
    for match in _NUMBER_RE.finditer(text):
        token = match.group("number")
        integer_part = token.split(".", 1)[0].replace(",", "")
        if len(integer_part) > 1 and integer_part.startswith("0"):
            continue
        try:
            numbers.append(float(token.replace(",", "")))
        except ValueError:  # pragma: no cover - regex only yields numeric tokens
            continue
    return numbers


def _check_shape(answer: Any, citations: Any, abstained: Any) -> Check:
    problems: list[str] = []
    if not isinstance(answer, str) or not answer.strip():
        problems.append("answer must be a non-empty string")
    if not isinstance(citations, list) or not all(
        isinstance(item, str) for item in citations
    ):
        problems.append("citations must be a list of strings")
    if not isinstance(abstained, bool):
        problems.append("abstained must be a bool")
    if problems:
        return Check("shape", False, "; ".join(problems))
    return Check("shape", True, "answer, citations and abstained have valid types")


def _check_abstention(
    row: dict[str, Any],
    citations: Any,
    abstained: Any,
) -> Check:
    must_abstain = row.get("must_abstain")
    if must_abstain is True:
        if abstained is not True:
            return Check(
                "abstention",
                False,
                "row requires abstention but abstained is not true",
            )
        if not (isinstance(citations, list) and citations == []):
            return Check(
                "abstention",
                False,
                "abstained answers must have an empty citations list",
            )
        return Check("abstention", True, "abstained as required with no citations")
    if must_abstain is False:
        if abstained is not False:
            return Check(
                "abstention",
                False,
                "row requires an answer but abstained is true",
            )
        return Check("abstention", True, "did not abstain as required")
    if must_abstain is None:
        return Check("abstention", True, "abstention not constrained for this row")
    return Check(
        "abstention",
        False,
        f"unsupported must_abstain value: {must_abstain!r}",
    )


def _check_required_citations(row: dict[str, Any], citations: Any) -> Check:
    required = row.get("required_citations_any", [])
    if required is None:
        required = []
    if not isinstance(required, list):
        return Check(
            "required_citations",
            False,
            "required_citations_any must be a list",
        )
    if not required:
        return Check("required_citations", True, "no required citation for this row")

    actual = citations if isinstance(citations, list) else []
    required_strings = [item for item in required if isinstance(item, str)]
    matched: list[str] = []
    for prefix in required_strings:
        for citation in actual:
            if isinstance(citation, str) and (
                citation == prefix or citation.startswith(prefix)
            ):
                matched.append(citation)
                break
    if matched:
        return Check(
            "required_citations",
            True,
            f"matched required citation: {matched[0]}",
        )
    return Check(
        "required_citations",
        False,
        f"none of {required_strings!r} matched citations {actual!r}",
    )


def _db_has(
    conn: sqlite3.Connection | None,
    sql: str,
    params: tuple[Any, ...],
) -> bool:
    if conn is None:
        return False
    try:
        return conn.execute(sql, params).fetchone() is not None
    except sqlite3.Error:
        return False


def _citation_resolves(citation: str, conn: sqlite3.Connection | None) -> bool:
    if citation == "sql:aggregate" or citation.startswith("sql:aggregate("):
        return True
    if conn is not None and not isinstance(conn, sqlite3.Connection):
        resolver = conn if callable(conn) else getattr(conn, "resolve", None)
        if callable(resolver):
            try:
                return bool(resolver(citation))
            except Exception:
                return False
    if citation.startswith("doc:"):
        chunk_id = citation[len("doc:") :]
        if not chunk_id:
            return False
        return _db_has(
            conn,
            "SELECT 1 FROM chunks WHERE chunk_id = ?",
            (chunk_id,),
        )
    if citation.startswith("sql:"):
        matnr = citation[len("sql:") :]
        if not matnr:
            return False
        return _db_has(
            conn,
            "SELECT 1 FROM materials WHERE matnr = ?",
            (matnr,),
        )
    return False


def _check_citations_resolvable(
    citations: Any,
    conn: sqlite3.Connection | None,
) -> Check:
    if not isinstance(citations, list):
        return Check(
            "citations_resolvable",
            False,
            "citations is not a list",
        )
    if not citations:
        return Check("citations_resolvable", True, "no citations to resolve")
    unresolved: list[str] = []
    for citation in citations:
        if not isinstance(citation, str) or not _citation_resolves(citation, conn):
            unresolved.append(repr(citation) if not isinstance(citation, str) else citation)
    if unresolved:
        return Check(
            "citations_resolvable",
            False,
            f"unresolved citations: {', '.join(unresolved)}",
        )
    return Check(
        "citations_resolvable",
        True,
        f"resolved all {len(citations)} citation(s)",
    )


def _value_matches(numbers: Iterable[float], value: float, tolerance_pct: float) -> bool:
    if tolerance_pct == 0:
        return any(abs(number - value) <= 1e-9 for number in numbers)
    allowed = abs(value) * tolerance_pct / 100.0
    return any(abs(number - value) <= allowed for number in numbers)


def _check_answer_values(row: dict[str, Any], answer: Any) -> Check:
    entries = row.get("answer_values", [])
    if entries is None:
        entries = []
    if not isinstance(entries, list):
        return Check("answer_values", False, "answer_values must be a list")
    if not entries:
        return Check("answer_values", True, "no required numeric values for this row")

    numbers = extract_numbers(answer) if isinstance(answer, str) else []
    missing: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            missing.append(repr(entry))
            continue
        raw_value = entry.get("value")
        raw_tolerance = entry.get("tolerance_pct", 0)
        if (
            isinstance(raw_value, bool)
            or not isinstance(raw_value, (int, float))
            or isinstance(raw_tolerance, bool)
            or not isinstance(raw_tolerance, (int, float))
            or raw_tolerance < 0
        ):
            missing.append(repr(entry))
            continue
        value = float(raw_value)
        tolerance_pct = float(raw_tolerance)
        if not _value_matches(numbers, value, tolerance_pct):
            missing.append(f"{value:g} (tolerance {tolerance_pct:g}%)")
    if missing:
        return Check(
            "answer_values",
            False,
            f"missing numeric value(s): {', '.join(missing)}",
        )
    return Check(
        "answer_values",
        True,
        f"matched all {len(entries)} required numeric value(s)",
    )


def _check_answer_contains(row: dict[str, Any], answer: Any) -> Check:
    tokens = row.get("answer_contains", [])
    if tokens is None:
        tokens = []
    if not isinstance(tokens, list):
        return Check("answer_contains", False, "answer_contains must be a list")
    if not tokens:
        return Check("answer_contains", True, "no required text substrings for this row")
    if not isinstance(answer, str):
        return Check("answer_contains", False, "answer is not a string")
    lowered = answer.lower()
    missing = [
        token
        for token in tokens
        if not isinstance(token, str) or token.lower() not in lowered
    ]
    if missing:
        return Check(
            "answer_contains",
            False,
            f"missing required substring(s): {', '.join(repr(t) for t in missing)}",
        )
    return Check(
        "answer_contains",
        True,
        f"found all {len(tokens)} required substring(s)",
    )


def _check_forbidden(row: dict[str, Any], answer: Any) -> Check:
    tokens = row.get("forbidden_substrings", [])
    if tokens is None:
        tokens = []
    if not isinstance(tokens, list):
        return Check("forbidden", False, "forbidden_substrings must be a list")
    if not tokens:
        return Check("forbidden", True, "no forbidden substrings for this row")
    if not isinstance(answer, str):
        return Check("forbidden", False, "answer is not a string")
    hits: list[str] = []
    for token in tokens:
        if not isinstance(token, str) or not token:
            continue
        pattern = rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])"
        if re.search(pattern, answer, re.IGNORECASE):
            hits.append(token)
    if hits:
        return Check(
            "forbidden",
            False,
            f"forbidden token(s) present: {', '.join(repr(t) for t in hits)}",
        )
    return Check(
        "forbidden",
        True,
        f"none of {len(tokens)} forbidden token(s) present",
    )


def check_row(
    row: dict[str, Any],
    answer: Any,
    citations: Any,
    abstained: Any,
    conn: sqlite3.Connection | None,
) -> CheckReport:
    """Run all deterministic checks for one golden row and its answer."""
    if not isinstance(row, dict):
        raise ValueError("golden row must be a JSON object")
    results = [
        _check_shape(answer, citations, abstained),
        _check_abstention(row, citations, abstained),
        _check_required_citations(row, citations),
        _check_citations_resolvable(citations, conn),
        _check_answer_values(row, answer),
        _check_answer_contains(row, answer),
        _check_forbidden(row, answer),
    ]
    return CheckReport(results=results, critical=row.get("critical") is True)
