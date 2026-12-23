"""Tests for the fixed-width material record parser."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from copilot.ingest.records import MaterialRecord, RecordError, parse_fixed_record

_FIELD_ORDER = (
    "matnr",
    "description",
    "family",
    "uom",
    "status",
    "stock",
    "cost",
    "updated",
    "location",
    "supplier",
)


def record_line(**overrides: str) -> str:
    """Build a valid 107-character record, with optional raw field overrides."""
    fields = {
        "matnr": "0000000042",
        "description": "Hex bolt M8".ljust(40),
        "family": "FASTEN",
        "uom": "EA  ",
        "status": "ACT",
        "stock": " 000123456",
        "cost": "+000004500",
        "updated": "20260315",
        "location": "A1    ",
        "supplier": "ACME CORP ",
    }
    fields.update(overrides)
    return "".join(fields[name] for name in _FIELD_ORDER)


def test_parse_valid_record() -> None:
    record = parse_fixed_record(record_line())

    assert record == MaterialRecord(
        matnr="0000000042",
        description="Hex bolt M8",
        family="FASTEN",
        uom="EA",
        status="ACT",
        stock=Decimal("1234.56"),
        cost=Decimal("45.00"),
        updated=date(2026, 3, 15),
        location="A1",
        supplier="ACME CORP",
    )
    assert isinstance(record.stock, Decimal)
    assert isinstance(record.cost, Decimal)
    assert isinstance(record.updated, date)
    assert str(record.stock) == "1234.56"
    assert str(record.cost) == "45.00"


def test_implied_decimals_for_space_and_plus_signs() -> None:
    record = parse_fixed_record(
        record_line(stock=" 000000001", cost="+000001234")
    )

    assert record.stock == Decimal("0.01")
    assert str(record.stock) == "0.01"
    assert record.cost == Decimal("12.34")
    assert str(record.cost) == "12.34"


def test_negative_sign_is_applied() -> None:
    record = parse_fixed_record(
        record_line(stock="-000123456", cost="-000004500")
    )

    assert record.stock == Decimal("-1234.56")
    assert str(record.stock) == "-1234.56"
    assert record.cost == Decimal("-45.00")
    assert str(record.cost) == "-45.00"


def test_negative_zero_is_normalized() -> None:
    record = parse_fixed_record(record_line(stock="-000000000"))

    assert record.stock == Decimal("0.00")
    assert str(record.stock) == "0.00"


def test_date_is_parsed_as_calendar_date() -> None:
    record = parse_fixed_record(record_line(updated="20240229"))

    assert record.updated == date(2024, 2, 29)


def test_padded_text_fields_are_trimmed() -> None:
    record = parse_fixed_record(
        record_line(
            description="  Padded description".ljust(40),
            family="CHEM  ",
            uom="KG  ",
            location="  B2  ",
            supplier="  SUPPLIER".ljust(10),
        )
    )

    assert record.description == "Padded description"
    assert record.family == "CHEM"
    assert record.uom == "KG"
    assert record.location == "B2"
    assert record.supplier == "SUPPLIER"


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        pytest.param(record_line()[:-1], "expected 107 characters, got 106", id="too-short"),
        pytest.param(record_line() + " ", "expected 107 characters, got 108", id="too-long"),
        pytest.param(record_line(matnr="00000000AB"), "matnr", id="matnr-letters"),
        pytest.param(record_line(matnr=" 000000042"), "matnr", id="matnr-space"),
        pytest.param(record_line(stock="*000123456"), "invalid stock", id="stock-bad-sign"),
        pytest.param(record_line(stock=" 00012X456"), "invalid stock", id="stock-letter"),
        pytest.param(record_line(cost="0000000450"), "invalid cost", id="cost-missing-sign"),
        pytest.param(record_line(cost=" 00000O001"), "invalid cost", id="cost-letter"),
        pytest.param(record_line(updated="20260230"), "invalid updated date", id="date-feb-30"),
        pytest.param(record_line(updated="2026031X"), "updated must be numeric", id="date-letter"),
    ],
)
def test_malformed_records_raise_record_error(line: str, reason: str) -> None:
    with pytest.raises(RecordError, match=reason):
        parse_fixed_record(line)


def test_material_record_quantizes_money_and_strips_strings() -> None:
    record = MaterialRecord(
        matnr=" 0000000042 ",
        description="  Bolt  ",
        family=" FASTEN ",
        uom=" EA ",
        status=" ACT ",
        stock=Decimal("12.3"),
        cost=Decimal("4.567"),
        updated=date(2026, 1, 2),
        location=" A1 ",
        supplier=" ACME ",
    )

    assert record.matnr == "0000000042"
    assert record.description == "Bolt"
    assert record.family == "FASTEN"
    assert record.uom == "EA"
    assert record.status == "ACT"
    assert record.location == "A1"
    assert record.supplier == "ACME"
    assert str(record.stock) == "12.30"
    assert str(record.cost) == "4.57"
