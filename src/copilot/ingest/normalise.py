"""Normalise raw supplier, code and material records with quarantine rules."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from copilot.ingest.records import RecordError, parse_fixed_record

QUARANTINE_REASONS: tuple[str, ...] = (
    "parse_error",
    "blank_description",
    "unknown_code",
    "orphan_supplier",
    "negative_stock",
    "invalid_date",
    "superseded_duplicate",
)


@dataclass(frozen=True)
class Supplier:
    supplier_id: str
    name: str
    country: str
    payment_terms: str


@dataclass(frozen=True)
class LegacyCode:
    code_type: str
    legacy_code: str
    canonical_code: str
    description: str


@dataclass(frozen=True)
class Material:
    matnr: str
    description: str
    family: str
    uom: str
    status: str
    stock: float
    cost: float
    updated: str
    location: str
    supplier: str


@dataclass(frozen=True)
class QuarantineEntry:
    reason: str
    matnr: str | None
    raw_line: str
    detail: str


@dataclass(frozen=True)
class NormaliseResult:
    materials: list[Material]
    quarantine: list[QuarantineEntry]
    raw_lines: int
    distinct_matnr: int


@dataclass(frozen=True)
class _Candidate:
    line_index: int
    raw_line: str
    updated: date
    material: Material


def parse_legacy_codes(path: Path) -> list[LegacyCode]:
    """Load legacy code mappings from a CSV file."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [
            LegacyCode(
                code_type=(row["code_type"] or "").strip(),
                legacy_code=(row["legacy_code"] or "").strip(),
                canonical_code=(row["canonical_code"] or "").strip(),
                description=(row["description"] or "").strip(),
            )
            for row in reader
        ]
    return rows


def build_code_map(rows: Iterable[LegacyCode]) -> dict[tuple[str, str], str]:
    """Build a ``(code_type, legacy_code) -> canonical_code`` lookup."""
    return {(row.code_type, row.legacy_code): row.canonical_code for row in rows}


def _map_code(
    code_map: Mapping[tuple[str, str], str], code_type: str, value: str
) -> str:
    try:
        return code_map[(code_type, value)]
    except KeyError as exc:
        raise ValueError(f"unknown {code_type} code: {value!r}") from exc


def parse_suppliers(
    path: Path, *, code_map: Mapping[tuple[str, str], str]
) -> list[Supplier]:
    """Load suppliers and map country and payment-term codes to canonical values."""
    suppliers: list[Supplier] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            supplier_id = (row["supplier_id"] or "").strip()
            suppliers.append(
                Supplier(
                    supplier_id=supplier_id,
                    name=(row["name"] or "").strip(),
                    country=_map_code(
                        code_map, "COUNTRY", (row["country"] or "").strip()
                    ),
                    payment_terms=_map_code(
                        code_map, "PAYMENT_TERM", (row["payment_terms"] or "").strip()
                    ),
                )
            )
    return suppliers


def _matnr_hint(raw_line: str) -> str | None:
    candidate = raw_line[0:10]
    if len(candidate) == 10 and candidate.isascii() and candidate.isdigit():
        return candidate
    return None


def _map_material_codes(
    record_codes: Mapping[str, str],
    code_map: Mapping[tuple[str, str], str],
) -> tuple[dict[str, str], str | None]:
    mapped: dict[str, str] = {}
    for code_type, value in record_codes.items():
        canonical = code_map.get((code_type, value))
        if canonical is None:
            return mapped, f"{code_type}={value}"
        mapped[code_type] = canonical
    return mapped, None


def normalise_materials(
    lines: Iterable[str],
    *,
    code_map: Mapping[tuple[str, str], str],
    supplier_ids: set[str],
) -> NormaliseResult:
    """Validate raw fixed-width lines and resolve duplicates by latest update."""
    raw_lines = 0
    distinct_matnr: set[str] = set()
    candidates: list[_Candidate] = []
    quarantined: list[tuple[int, QuarantineEntry]] = []

    for line_index, raw_line in enumerate(lines):
        raw_lines += 1
        matnr_hint = _matnr_hint(raw_line)
        if matnr_hint is not None:
            distinct_matnr.add(matnr_hint)

        try:
            record = parse_fixed_record(raw_line)
        except RecordError as exc:
            reason = exc.reason if exc.reason in QUARANTINE_REASONS else "parse_error"
            quarantined.append(
                (
                    line_index,
                    QuarantineEntry(
                        reason=reason,
                        matnr=matnr_hint,
                        raw_line=raw_line,
                        detail=str(exc),
                    ),
                )
            )
            continue

        def reject(reason: str, detail: str) -> None:
            quarantined.append(
                (
                    line_index,
                    QuarantineEntry(
                        reason=reason,
                        matnr=record.matnr,
                        raw_line=raw_line,
                        detail=detail,
                    ),
                )
            )

        if not record.description:
            reject("blank_description", "description is blank")
            continue

        mapped, unknown = _map_material_codes(
            {
                "FAMILY": record.family,
                "UOM": record.uom,
                "STATUS": record.status,
                "LOCATION": record.location,
            },
            code_map,
        )
        if unknown is not None:
            reject("unknown_code", f"unknown code {unknown}")
            continue

        if record.supplier not in supplier_ids:
            reject("orphan_supplier", f"unknown supplier {record.supplier!r}")
            continue

        if record.stock < 0:
            reject("negative_stock", f"negative stock {record.stock}")
            continue

        material = Material(
            matnr=record.matnr,
            description=record.description,
            family=mapped["FAMILY"],
            uom=mapped["UOM"],
            status=mapped["STATUS"],
            stock=float(record.stock),
            cost=float(record.cost),
            updated=record.updated.isoformat(),
            location=mapped["LOCATION"],
            supplier=record.supplier,
        )
        candidates.append(
            _Candidate(
                line_index=line_index,
                raw_line=raw_line,
                updated=record.updated,
                material=material,
            )
        )

    by_matnr: dict[str, list[_Candidate]] = {}
    for candidate in candidates:
        by_matnr.setdefault(candidate.material.matnr, []).append(candidate)

    winners: dict[str, _Candidate] = {}
    for matnr, group in by_matnr.items():
        winner = max(group, key=lambda item: (item.updated, item.line_index))
        winners[matnr] = winner
        for candidate in group:
            if candidate.line_index == winner.line_index:
                continue
            quarantined.append(
                (
                    candidate.line_index,
                    QuarantineEntry(
                        reason="superseded_duplicate",
                        matnr=matnr,
                        raw_line=candidate.raw_line,
                        detail=(
                            f"superseded by updated {winner.updated.isoformat()} "
                            f"on line {winner.line_index + 1}"
                        ),
                    ),
                )
            )

    materials = sorted(
        (candidate.material for candidate in winners.values()),
        key=lambda material: material.matnr,
    )
    quarantine = [entry for _, entry in sorted(quarantined, key=lambda pair: pair[0])]
    return NormaliseResult(
        materials=materials,
        quarantine=quarantine,
        raw_lines=raw_lines,
        distinct_matnr=len(distinct_matnr),
    )
