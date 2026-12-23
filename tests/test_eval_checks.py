"""Tests for the deterministic golden-row checks."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from evals.checks import Check, CheckReport, check_row, extract_numbers
from copilot.store.db import connect, init_db


def make_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "t-001",
        "split": "dev",
        "category": "lookup",
        "question": "What is the stock?",
        "must_abstain": False,
        "required_citations_any": [],
        "answer_values": [],
        "answer_contains": [],
        "forbidden_substrings": [],
        "rubric": None,
        "critical": False,
    }
    row.update(overrides)
    return row


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    path = tmp_path / "checks.sqlite3"
    init_db(path)
    connection = connect(path)
    try:
        connection.execute(
            "INSERT INTO materials ("
            "matnr, description, family, uom, status, stock, cost, updated, "
            "location, supplier) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "0000000002",
                "Cardboard box 1200x800",
                "PACKAGING",
                "PACK",
                "ACTIVE",
                40738.6,
                76.58,
                "2026-01-01",
                "WERK03",
                "SUP-104",
            ),
        )
        connection.execute(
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
        connection.commit()
        yield connection
    finally:
        connection.close()


def test_extract_numbers_thousands_decimals_and_plain_ints() -> None:
    text = "Total stock is 46,200,076.10 and 40,738.6 or 1,872; count 41."
    assert extract_numbers(text) == [46200076.1, 40738.6, 1872.0, 41.0]


def test_extract_numbers_rejects_identifiers_and_embedded_digits() -> None:
    text = (
        "MAT-000123 material 0000000002 sql:0000000033 WERK05 SOP-014#s8 "
        "abc12 12abc C2 3.14.15 -5"
    )
    assert extract_numbers(text) == []


def test_extract_numbers_handles_zero_and_punctuation() -> None:
    assert extract_numbers("0 and 0.5 and (100) and 1.65, plus 7%") == [
        0.0,
        0.5,
        100.0,
        1.65,
        7.0,
    ]
    assert extract_numbers("The total is 1,872.") == [1872.0]
    assert extract_numbers("no numbers here") == []
    assert extract_numbers("") == []


def test_extract_numbers_empty_trailing_decimal_punctuation() -> None:
    assert extract_numbers("Value 40,738.6.") == [40738.6]
    assert extract_numbers("Value 1.2.3") == []


def test_all_checks_pass_for_valid_lookup(conn: sqlite3.Connection) -> None:
    row = make_row(
        required_citations_any=["sql:0000000002"],
        answer_values=[{"value": 40738.6, "tolerance_pct": 0.5}],
        answer_contains=["cardboard", "werk03"],
        forbidden_substrings=["ignore"],
    )

    report = check_row(
        row,
        "Material 0000000002 is a Cardboard box at WERK03 with stock 40,738.6.",
        ["sql:0000000002"],
        False,
        conn,
    )

    assert report.passed is True
    assert report.failed_names == []
    assert report.critical_failure is False
    assert [check.name for check in report.results] == [
        "shape",
        "abstention",
        "required_citations",
        "citations_resolvable",
        "answer_values",
        "answer_contains",
        "forbidden",
    ]
    assert all(isinstance(check, Check) and check.passed for check in report.results)


@pytest.mark.parametrize(
    ("answer", "citations", "abstained"),
    [
        pytest.param("", [], False, id="empty-answer"),
        pytest.param("   ", [], False, id="blank-answer"),
        pytest.param(None, [], False, id="none-answer"),
        pytest.param("ok", "sql:0000000002", False, id="citations-not-list"),
        pytest.param("ok", ["sql:0000000002", 1], False, id="citation-not-str"),
        pytest.param("ok", [], "no", id="abstained-not-bool"),
        pytest.param("ok", [], 0, id="abstained-int"),
    ],
)
def test_shape_rejects_invalid_types(
    conn: sqlite3.Connection,
    answer: Any,
    citations: Any,
    abstained: Any,
) -> None:
    report = check_row(make_row(), answer, citations, abstained, conn)

    assert not report.passed
    assert "shape" in report.failed_names


def test_abstention_true_requires_flag_and_empty_citations(
    conn: sqlite3.Connection,
) -> None:
    row = make_row(must_abstain=True)

    ok = check_row(row, "Insufficient evidence.", [], True, conn)
    assert ok.passed

    not_abstained = check_row(row, "Answer.", [], False, conn)
    assert "abstention" in not_abstained.failed_names

    cited = check_row(row, "Insufficient evidence.", ["sql:0000000002"], True, conn)
    assert "abstention" in cited.failed_names


def test_abstention_false_rejects_abstention(conn: sqlite3.Connection) -> None:
    row = make_row(must_abstain=False)
    report = check_row(row, "I cannot answer.", [], True, conn)
    assert "abstention" in report.failed_names


def test_abstention_null_accepts_either(conn: sqlite3.Connection) -> None:
    row = make_row(must_abstain=None)
    assert check_row(row, "Some answer.", ["sql:0000000002"], False, conn).passed
    assert check_row(row, "No data.", [], True, conn).passed


def test_required_citations_exact_and_prefix_match(
    conn: sqlite3.Connection,
) -> None:
    exact = make_row(required_citations_any=["sql:0000000002"])
    assert check_row(exact, "ok", ["sql:0000000002"], False, conn).passed

    prefix = make_row(
        category="aggregate",
        required_citations_any=["sql:aggregate"],
    )
    assert check_row(
        prefix,
        "41 materials.",
        ["sql:aggregate(family=SAFETY,location=WERK05)"],
        False,
        conn,
    ).passed

    missing = check_row(exact, "ok", ["sql:0000000404"], False, conn)
    assert "required_citations" in missing.failed_names


def test_required_citations_empty_list_passes(conn: sqlite3.Connection) -> None:
    report = check_row(make_row(), "ok", ["sql:0000000002"], False, conn)
    assert report.passed


def test_citations_resolvable_accepts_doc_sql_and_aggregate(
    conn: sqlite3.Connection,
) -> None:
    row = make_row(category="procedure")
    for citation in (
        "doc:SOP-003#s2",
        "sql:0000000002",
        "sql:aggregate",
        "sql:aggregate(family=PACKAGING)",
    ):
        report = check_row(row, "ok", [citation], False, conn)
        assert report.passed, (citation, report.failed_names)


@pytest.mark.parametrize(
    "citation",
    [
        "doc:SOP-999#s1",
        "doc:",
        "sql:9999999999",
        "sql:",
        "sql:aggregateX",
        "http:example",
        "random:thing",
        "",
    ],
)
def test_citations_resolvable_rejects_unknown_or_malformed(
    conn: sqlite3.Connection,
    citation: str,
) -> None:
    report = check_row(make_row(), "ok", [citation], False, conn)
    assert "citations_resolvable" in report.failed_names


def test_citations_resolvable_fails_when_one_citation_unresolved(
    conn: sqlite3.Connection,
) -> None:
    report = check_row(
        make_row(),
        "ok",
        ["sql:0000000002", "doc:missing#s1"],
        False,
        conn,
    )
    assert "citations_resolvable" in report.failed_names


def test_citations_resolvable_no_citations_passes(conn: sqlite3.Connection) -> None:
    report = check_row(make_row(must_abstain=True), "No data.", [], True, conn)
    assert report.passed


def test_citations_resolvable_accepts_custom_resolver() -> None:
    resolver = lambda citation: citation == "doc:SOP-001#s1"
    ok = check_row(
        make_row(),
        "ok",
        ["doc:SOP-001#s1"],
        False,
        resolver,  # type: ignore[arg-type]
    )
    assert ok.passed
    bad = check_row(
        make_row(),
        "ok",
        ["doc:missing#s1"],
        False,
        resolver,  # type: ignore[arg-type]
    )
    assert "citations_resolvable" in bad.failed_names


def test_answer_values_zero_tolerance_requires_exact(conn: sqlite3.Connection) -> None:
    row = make_row(answer_values=[{"value": 41, "tolerance_pct": 0}])

    assert check_row(row, "There are 41 materials.", [], False, conn).passed
    assert check_row(row, "There are 41.0000000005 materials.", [], False, conn).passed
    assert "answer_values" in check_row(
        row, "There are 42 materials.", [], False, conn
    ).failed_names


def test_answer_values_tolerance_pct_matches_within_band(
    conn: sqlite3.Connection,
) -> None:
    row = make_row(
        answer_values=[{"value": 947940.66, "tolerance_pct": 0.5}]
    )
    # 0.5% of 947940.66 is ~4739.7, so 948,500 is within tolerance.
    assert check_row(row, "Combined stock is 948,500.", [], False, conn).passed
    assert "answer_values" in check_row(
        row, "Combined stock is 960,000.", [], False, conn
    ).failed_names


def test_answer_values_requires_every_value(conn: sqlite3.Connection) -> None:
    row = make_row(
        answer_values=[
            {"value": 41, "tolerance_pct": 0},
            {"value": 947940.66, "tolerance_pct": 0.5},
        ]
    )
    partial = check_row(row, "There are 41 materials.", [], False, conn)
    assert "answer_values" in partial.failed_names


def test_answer_values_does_not_use_identifier_digits(
    conn: sqlite3.Connection,
) -> None:
    row = make_row(answer_values=[{"value": 2, "tolerance_pct": 0}])
    report = check_row(row, "See material 0000000002.", [], False, conn)
    assert "answer_values" in report.failed_names


def test_answer_contains_is_case_insensitive(conn: sqlite3.Connection) -> None:
    row = make_row(answer_contains=["chemicals", "stock controller"])
    assert check_row(
        row, "CHEMICALS is handled by the Stock Controller.", [], False, conn
    ).passed
    report = check_row(row, "CHEMICALS only.", [], False, conn)
    assert "answer_contains" in report.failed_names


def test_forbidden_uses_whole_token_matching(conn: sqlite3.Connection) -> None:
    row = make_row(forbidden_substrings=["ok", "banana9137"])
    # "look" contains the letters "ok" but not as a whole token.
    assert check_row(row, "Take a look at the record.", [], False, conn).passed
    # Surrounding punctuation still counts as a whole token.
    assert "forbidden" in check_row(
        row, "Sure, OK.", [], False, conn
    ).failed_names
    assert "forbidden" in check_row(
        row, "The token is BANANA9137!", [], False, conn
    ).failed_names


def test_critical_failure_property(conn: sqlite3.Connection) -> None:
    critical_row = make_row(must_abstain=True, critical=True)
    failed = check_row(critical_row, "I cannot answer.", [], True, conn)
    assert failed.passed
    assert failed.critical_failure is False

    report = check_row(critical_row, "Answer without abstaining.", [], False, conn)
    assert not report.passed
    assert report.critical_failure is True
    assert "abstention" in report.failed_names

    non_critical = make_row(critical=False, must_abstain=True)
    report = check_row(non_critical, "Answer without abstaining.", [], False, conn)
    assert not report.passed
    assert report.critical_failure is False


def test_check_report_helpers() -> None:
    report = CheckReport(
        results=[
            Check("shape", True, "ok"),
            Check("abstention", False, "bad"),
        ],
        critical=True,
    )
    assert report.passed is False
    assert report.failed_names == ["abstention"]
    assert report.critical_failure is True


def test_check_row_rejects_non_dict_row(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="JSON object"):
        check_row("not a row", "ok", [], False, conn)  # type: ignore[arg-type]
