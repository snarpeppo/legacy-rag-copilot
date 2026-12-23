"""Tests for normalisation, code mapping and quarantine rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from copilot.ingest.normalise import (
    Material,
    QuarantineEntry,
    build_code_map,
    normalise_materials,
    parse_legacy_codes,
    parse_suppliers,
)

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
_FIELD_WIDTHS = {
    "matnr": 10,
    "description": 40,
    "family": 6,
    "uom": 4,
    "status": 3,
    "stock": 10,
    "cost": 10,
    "updated": 8,
    "location": 6,
    "supplier": 10,
}

CODE_MAP = {
    ("FAMILY", "F03"): "FASTENERS",
    ("FAMILY", "F01"): "SEALS",
    ("UOM", "ST"): "PCS",
    ("UOM", "KG"): "KG",
    ("STATUS", "A"): "ACTIVE",
    ("LOCATION", "W01"): "WERK01",
}
SUPPLIER_IDS = {"SUP-001", "SUP-002"}


def record_line(**overrides: str) -> str:
    """Build a 107-character record using legacy codes by default."""
    fields = {
        "matnr": "0000000001",
        "description": "Hex bolt M8",
        "family": "F03",
        "uom": "ST",
        "status": "A",
        "stock": " 000001234",
        "cost": " 000004500",
        "updated": "20260315",
        "location": "W01",
        "supplier": "SUP-001",
    }
    fields.update(overrides)
    line = "".join(
        fields[name].ljust(_FIELD_WIDTHS[name]) for name in _FIELD_ORDER
    )
    assert len(line) == 107, len(line)
    return line


def normalise(*lines: str):
    return normalise_materials(
        lines,
        code_map=CODE_MAP,
        supplier_ids=set(SUPPLIER_IDS),
    )


def test_normalise_maps_codes_and_fields() -> None:
    result = normalise(record_line())

    assert result.raw_lines == 1
    assert result.distinct_matnr == 1
    assert result.quarantine == []
    assert result.materials == [
        Material(
            matnr="0000000001",
            description="Hex bolt M8",
            family="FASTENERS",
            uom="PCS",
            status="ACTIVE",
            stock=12.34,
            cost=45.0,
            updated="2026-03-15",
            location="WERK01",
            supplier="SUP-001",
        )
    ]


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        pytest.param(record_line()[:-1], "parse_error", id="short-line"),
        pytest.param(record_line(stock=" 00012X456"), "parse_error", id="bad-stock"),
        pytest.param(record_line(cost="0000000450"), "parse_error", id="bad-cost"),
        pytest.param(record_line(updated="20260230"), "invalid_date", id="bad-date"),
        pytest.param(record_line(updated="20261301"), "invalid_date", id="bad-month"),
        pytest.param(record_line(updated="2026031X"), "invalid_date", id="date-letters"),
        pytest.param(record_line(description="   "), "blank_description", id="blank-desc"),
        pytest.param(record_line(family="F99"), "unknown_code", id="unknown-family"),
        pytest.param(record_line(uom="ZZ"), "unknown_code", id="unknown-uom"),
        pytest.param(record_line(status="X"), "unknown_code", id="unknown-status"),
        pytest.param(record_line(location="W99"), "unknown_code", id="unknown-location"),
        pytest.param(record_line(supplier="SUP-999"), "orphan_supplier", id="orphan"),
        pytest.param(record_line(stock="-000001000"), "negative_stock", id="negative"),
    ],
)
def test_single_line_quarantine_reasons(line: str, reason: str) -> None:
    result = normalise(line)

    assert result.materials == []
    assert result.raw_lines == 1
    assert len(result.quarantine) == 1
    entry = result.quarantine[0]
    assert entry.reason == reason
    assert entry.raw_line == line
    assert entry.detail
    if reason in {"parse_error", "invalid_date"}:
        assert entry.matnr == "0000000001"
    else:
        assert entry.matnr == "0000000001"


def test_latest_updated_wins_regardless_of_line_order() -> None:
    newest = record_line(description="Newest", updated="20260301")
    middle = record_line(description="Middle", updated="20260201")
    oldest = record_line(description="Oldest", updated="20260101")

    result = normalise(newest, oldest, middle)

    assert [material.description for material in result.materials] == ["Newest"]
    assert len(result.quarantine) == 2
    assert {entry.reason for entry in result.quarantine} == {"superseded_duplicate"}
    assert {entry.raw_line for entry in result.quarantine} == {oldest, middle}


def test_tie_goes_to_last_occurrence() -> None:
    first = record_line(description="First copy", updated="20260301")
    second = record_line(description="Second copy", updated="20260301")

    result = normalise(first, second)

    assert [material.description for material in result.materials] == ["Second copy"]
    assert result.quarantine == [
        QuarantineEntry(
            reason="superseded_duplicate",
            matnr="0000000001",
            raw_line=first,
            detail=result.quarantine[0].detail,
        )
    ]


def test_distinct_matnr_and_quarantine_ordering() -> None:
    line_a = record_line(matnr="0000000002", description="Seal", family="F01")
    line_b = record_line(matnr="0000000001", description="", updated="20260230")
    line_c = record_line(matnr="0000000001", description="Bolt")

    result = normalise(line_a, line_b, line_c)

    assert result.raw_lines == 3
    assert result.distinct_matnr == 2
    assert [material.matnr for material in result.materials] == [
        "0000000001",
        "0000000002",
    ]
    assert [entry.reason for entry in result.quarantine] == ["invalid_date"]
    assert result.quarantine[0].raw_line == line_b


def test_parse_codes_and_suppliers_maps_canonical_values(tmp_path: Path) -> None:
    codes_path = tmp_path / "legacy_codes.csv"
    codes_path.write_text(
        "code_type,legacy_code,canonical_code,description\n"
        "FAMILY,F03,FASTENERS,Family code\n"
        "COUNTRY,DE,GERMANY,Country code\n"
        "PAYMENT_TERM,N30,NET30,Terms\n",
        encoding="utf-8",
    )
    codes = parse_legacy_codes(codes_path)
    assert len(codes) == 3
    code_map = build_code_map(codes)

    suppliers_path = tmp_path / "suppliers.csv"
    suppliers_path.write_text(
        "supplier_id,name,country,payment_terms\n"
        "SUP-001, Nordhafen Industrie GmbH ,DE,N30\n",
        encoding="utf-8",
    )
    suppliers = parse_suppliers(suppliers_path, code_map=code_map)
    assert len(suppliers) == 1
    supplier = suppliers[0]
    assert supplier.supplier_id == "SUP-001"
    assert supplier.name == "Nordhafen Industrie GmbH"
    assert supplier.country == "GERMANY"
    assert supplier.payment_terms == "NET30"
