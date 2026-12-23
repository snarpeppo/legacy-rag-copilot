"""End-to-end ingest: generate, normalise, validate and load into SQLite."""

from __future__ import annotations

from pydantic import BaseModel

from copilot.config import Settings
from copilot.ingest.docs import ParsedDoc, parse_docs_dir
from copilot.ingest.generator import DatasetManifest, ensure_dataset
from copilot.ingest.normalise import (
    LegacyCode,
    NormaliseResult,
    Supplier,
    build_code_map,
    normalise_materials,
    parse_legacy_codes,
    parse_suppliers,
)
from copilot.store.db import connect, init_db

# Dataset tables are wiped and reloaded atomically; materials and llm_calls
# keep their schema, and llm_calls is never touched by ingest.
_DATASET_TABLES: tuple[str, ...] = (
    "chunk_vectors",
    "chunks",
    "docs",
    "quarantine",
    "legacy_codes",
    "suppliers",
    "materials",
)


class IngestReport(BaseModel):
    """Compact summary printed by ``copilot ingest``."""

    raw_lines: int
    distinct_matnr: int
    loaded: int
    loaded_pct: float
    quarantine_by_reason: dict[str, int]
    superseded: int
    docs: int
    chunks: int


def _load_database(
    settings: Settings,
    *,
    legacy_codes: list[LegacyCode],
    suppliers: list[Supplier],
    result: NormaliseResult,
    parsed_docs: list[ParsedDoc],
) -> None:
    init_db(settings.database_path)
    conn = connect(settings.database_path)
    try:
        with conn:
            for table in _DATASET_TABLES:
                conn.execute(f"DELETE FROM {table}")
            conn.executemany(
                "INSERT INTO legacy_codes "
                "(code_type, legacy_code, canonical_code, description) "
                "VALUES (?, ?, ?, ?)",
                [
                    (
                        code.code_type,
                        code.legacy_code,
                        code.canonical_code,
                        code.description,
                    )
                    for code in legacy_codes
                ],
            )
            conn.executemany(
                "INSERT INTO suppliers "
                "(supplier_id, name, country, payment_terms) VALUES (?, ?, ?, ?)",
                [
                    (
                        supplier.supplier_id,
                        supplier.name,
                        supplier.country,
                        supplier.payment_terms,
                    )
                    for supplier in suppliers
                ],
            )
            conn.executemany(
                "INSERT INTO materials ("
                "matnr, description, family, uom, status, stock, cost, updated, "
                "location, supplier"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        material.matnr,
                        material.description,
                        material.family,
                        material.uom,
                        material.status,
                        material.stock,
                        material.cost,
                        material.updated,
                        material.location,
                        material.supplier,
                    )
                    for material in result.materials
                ],
            )
            conn.executemany(
                "INSERT INTO quarantine (reason, matnr, raw_line, detail) "
                "VALUES (?, ?, ?, ?)",
                [
                    (entry.reason, entry.matnr, entry.raw_line, entry.detail)
                    for entry in result.quarantine
                ],
            )
            docs = [parsed.doc for parsed in parsed_docs]
            chunks = [chunk for parsed in parsed_docs for chunk in parsed.chunks]
            conn.executemany(
                "INSERT INTO docs (doc_id, title, status, superseded_by) "
                "VALUES (?, ?, ?, ?)",
                [
                    (doc.doc_id, doc.title, doc.status, doc.superseded_by)
                    for doc in docs
                ],
            )
            conn.executemany(
                "INSERT INTO chunks ("
                "chunk_id, doc_id, section_no, section_title, text, content_hash"
                ") VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.section_no,
                        chunk.section_title,
                        chunk.text,
                        chunk.content_hash,
                    )
                    for chunk in chunks
                ],
            )
    finally:
        conn.close()


def ingest(seed: int, settings: Settings) -> IngestReport:
    """Generate the dataset if needed, normalise it and reload the store."""
    data_dir = settings.data_dir
    manifest: DatasetManifest = ensure_dataset(seed, data_dir)

    legacy_codes = parse_legacy_codes(manifest.legacy_codes_csv)
    code_map = build_code_map(legacy_codes)
    suppliers = parse_suppliers(manifest.suppliers_csv, code_map=code_map)
    supplier_ids = {supplier.supplier_id for supplier in suppliers}

    raw_lines = manifest.materials_fixed.read_text(encoding="ascii").splitlines()
    result = normalise_materials(
        raw_lines,
        code_map=code_map,
        supplier_ids=supplier_ids,
    )
    parsed_docs = parse_docs_dir(manifest.docs_dir)

    _load_database(
        settings,
        legacy_codes=legacy_codes,
        suppliers=suppliers,
        result=result,
        parsed_docs=parsed_docs,
    )

    quarantine_by_reason: dict[str, int] = {}
    for entry in result.quarantine:
        quarantine_by_reason[entry.reason] = (
            quarantine_by_reason.get(entry.reason, 0) + 1
        )
    loaded = len(result.materials)
    loaded_pct = (
        round(100.0 * loaded / result.distinct_matnr, 2)
        if result.distinct_matnr
        else 0.0
    )
    return IngestReport(
        raw_lines=result.raw_lines,
        distinct_matnr=result.distinct_matnr,
        loaded=loaded,
        loaded_pct=loaded_pct,
        quarantine_by_reason=dict(sorted(quarantine_by_reason.items())),
        superseded=quarantine_by_reason.get("superseded_duplicate", 0),
        docs=len(parsed_docs),
        chunks=sum(len(parsed.chunks) for parsed in parsed_docs),
    )
