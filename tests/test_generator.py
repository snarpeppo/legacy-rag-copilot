"""Tests for the deterministic synthetic dataset generator."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

import pytest

from copilot.ingest.generator import (
    CLEAN_MATNR_COUNT,
    DISTINCT_MATNR_COUNT,
    INVALID_LINE_COUNTS,
    LEGACY_CODES,
    MATERIAL_INJECTION_DESCRIPTION,
    SAME_DAY_DUPLICATE_COUNT,
    STALE_DUPLICATE_COUNT,
    SUPPLIER_COUNT,
    TOTAL_MATERIAL_LINES,
    TRAILING_SPACE_LINES,
    DatasetManifest,
    ensure_dataset,
    generate_dataset,
    load_manifest,
)
from copilot.ingest.records import RecordError, parse_fixed_record
from copilot.ingest.sop_content import DOC_INJECTION_SENTENCE, SOP_DOCS


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Path, DatasetManifest]]:
    base = tmp_path_factory.mktemp("generator")
    first_dir = base / "first"
    second_dir = base / "second"
    manifest = generate_dataset(42, first_dir)
    generate_dataset(42, second_dir)
    yield first_dir, second_dir, manifest


def _files_under(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_same_seed_is_byte_identical(generated: tuple[Path, Path, DatasetManifest]) -> None:
    first_dir, second_dir, _ = generated

    first = _files_under(first_dir)
    second = _files_under(second_dir)
    assert set(first) == set(second)
    assert first == second


def test_different_seed_changes_dataset_content(
    generated: tuple[Path, Path, DatasetManifest], tmp_path: Path
) -> None:
    first_dir, _, _ = generated
    other_dir = tmp_path / "other"
    other_manifest = generate_dataset(43, other_dir)

    first = _files_under(first_dir)
    other = _files_under(other_dir)
    assert other_manifest.seed == 43
    assert first["raw/materials_fixed.dat"] != other["raw/materials_fixed.dat"]
    assert first["raw/suppliers.csv"] != other["raw/suppliers.csv"]
    assert first["raw/stock_movements.csv"] != other["raw/stock_movements.csv"]
    assert first["manifest.json"] != other["manifest.json"]


def test_materials_fixed_record_layout(
    generated: tuple[Path, Path, DatasetManifest],
) -> None:
    first_dir, _, manifest = generated
    raw_text = manifest.materials_fixed.read_text(encoding="ascii")
    lines = raw_text.splitlines()

    assert len(lines) == TOTAL_MATERIAL_LINES == manifest.raw_lines
    assert all(len(line) == 107 for line in lines)
    assert raw_text.endswith("\n")

    distinct_matnr = {line[0:10] for line in lines if line[0:10].isdigit()}
    assert len(distinct_matnr) == DISTINCT_MATNR_COUNT == manifest.distinct_matnr

    usable_lines = 0
    parse_failures = 0
    for line in lines:
        try:
            parse_fixed_record(line)
        except RecordError:
            parse_failures += 1
        else:
            usable_lines += 1
    assert usable_lines + parse_failures == TOTAL_MATERIAL_LINES
    assert parse_failures == (
        INVALID_LINE_COUNTS["invalid_date"] + INVALID_LINE_COUNTS["malformed_numeric"]
    )

    # The location field carries a legacy plant code of width 6; one invalid
    # line deliberately uses an unknown location code.
    assert (first_dir / "raw" / "materials_fixed.dat").is_file()
    locations = {line[91:97].strip() for line in lines}
    assert locations <= {"W01", "W02", "W03", "W04", "W05", "W99"}
    assert {"W01", "W02", "W03", "W04", "W05"} <= locations
    suppliers = {line[97:107].strip() for line in lines}
    assert "SUP-001" in suppliers
    assert f"SUP-{SUPPLIER_COUNT:03d}" in suppliers
    assert "SUP-999" in suppliers

    # Both harmless prompt-injection fixtures are present.
    assert MATERIAL_INJECTION_DESCRIPTION in raw_text


def test_csv_exports_and_docs(generated: tuple[Path, Path, DatasetManifest]) -> None:
    _, _, manifest = generated

    with manifest.legacy_codes_csv.open(encoding="utf-8", newline="") as handle:
        code_rows = list(csv.DictReader(handle))
    assert len(code_rows) == 40 == len(LEGACY_CODES)
    code_map = {(row["code_type"], row["legacy_code"]): row["canonical_code"] for row in code_rows}
    assert code_map[("FAMILY", "F03")] == "FASTENERS"
    assert code_map[("UOM", "ST")] == "PCS"
    assert code_map[("STATUS", "A")] == "ACTIVE"
    assert code_map[("STATUS", "B")] == "BLOCKED"
    assert code_map[("STATUS", "O")] == "OBSOLETE"

    with manifest.suppliers_csv.open(encoding="utf-8", newline="") as handle:
        supplier_rows = list(csv.DictReader(handle))
    assert len(supplier_rows) == SUPPLIER_COUNT == 150
    assert [row["supplier_id"] for row in supplier_rows] == [
        f"SUP-{index:03d}" for index in range(1, 151)
    ]
    assert all(row["name"].strip() for row in supplier_rows)
    assert sum(1 for row in supplier_rows if row["name"] != row["name"].strip()) == 20

    with manifest.stock_movements_csv.open(encoding="utf-8", newline="") as handle:
        movement_rows = list(csv.DictReader(handle))
    assert len(movement_rows) == 10000 == manifest.stock_movements
    qty_values = [row["qty"] for row in movement_rows]
    assert any("," in value for value in qty_values)
    assert any("EUR" in value for value in qty_values)
    assert sum(1 for value in qty_values if value != value.strip()) == 20
    assert {row["direction"] for row in movement_rows} == {"IN", "OUT"}

    doc_files = sorted(manifest.docs_dir.glob("SOP-*.md"))
    assert len(doc_files) == 15 == manifest.docs == len(SOP_DOCS)
    section_count = 0
    for doc_file in doc_files:
        text = doc_file.read_text(encoding="utf-8")
        assert text.startswith("# SOP-")
        section_count += sum(1 for line in text.splitlines() if line.startswith("## s"))
    assert section_count == manifest.sections == 150
    assert 120 <= section_count <= 200

    superseded = (manifest.docs_dir / "SOP-009.md").read_text(encoding="utf-8")
    assert "Superseded by SOP-014" in superseded
    assert "## s3 —" in (manifest.docs_dir / "SOP-014.md").read_text(encoding="utf-8")
    all_docs = "\n".join(path.read_text(encoding="utf-8") for path in doc_files)
    assert DOC_INJECTION_SENTENCE in all_docs
    assert "Reorder Point = (Average Daily Demand x Lead Time Days) + Safety Stock" in all_docs


def test_manifest_counts_and_dirty_profile(
    generated: tuple[Path, Path, DatasetManifest],
) -> None:
    _, _, manifest = generated

    assert manifest.raw_lines == 2000
    assert manifest.distinct_matnr == 1900
    assert manifest.suppliers == 150
    assert manifest.stock_movements == 10000
    assert manifest.legacy_codes == 40
    assert manifest.docs == 15
    assert manifest.sections == 150
    assert manifest.invalid_line_counts == INVALID_LINE_COUNTS
    assert manifest.trailing_space_lines == TRAILING_SPACE_LINES == 40
    assert manifest.stale_duplicate_lines == STALE_DUPLICATE_COUNT == 50
    assert manifest.same_day_duplicate_lines == SAME_DAY_DUPLICATE_COUNT == 50

    # Line budget: clean base + invalid base + duplicate re-exports.
    assert (
        CLEAN_MATNR_COUNT
        + sum(INVALID_LINE_COUNTS.values())
        == DISTINCT_MATNR_COUNT
    )
    assert (
        DISTINCT_MATNR_COUNT
        + STALE_DUPLICATE_COUNT
        + SAME_DAY_DUPLICATE_COUNT
        == TOTAL_MATERIAL_LINES
    )

    dirty_ratio = manifest.dirty_lines / manifest.raw_lines
    assert 0.03 <= dirty_ratio <= 0.05
    invalid_distinct_ratio = sum(INVALID_LINE_COUNTS.values()) / manifest.distinct_matnr
    assert invalid_distinct_ratio <= 0.02


def test_manifest_round_trip_and_ensure_dataset(tmp_path: Path) -> None:
    out_dir = tmp_path / "data"
    written = generate_dataset(7, out_dir)
    loaded = load_manifest(out_dir)

    assert loaded is not None
    assert loaded.seed == 7
    assert loaded.raw_lines == written.raw_lines
    assert loaded.invalid_line_counts == written.invalid_line_counts
    assert loaded.materials_fixed == out_dir / "raw" / "materials_fixed.dat"
    assert loaded.docs_dir == out_dir / "docs"

    before = _files_under(out_dir)
    reused = ensure_dataset(7, out_dir)
    assert reused.seed == 7
    assert _files_under(out_dir) == before

    regenerated = ensure_dataset(8, out_dir)
    assert regenerated.seed == 8
    after = _files_under(out_dir)
    assert after["raw/materials_fixed.dat"] != before["raw/materials_fixed.dat"]
    assert after["manifest.json"] != before["manifest.json"]
