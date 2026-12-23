"""Parse generated SOP markdown files into docs and section chunks."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

_TITLE_RE = re.compile(r"^#\s+(SOP-\d{3})\s+[—–-]\s+(.+?)\s*$")
_SECTION_RE = re.compile(r"^##\s+s(\d+)\s+[—–-]\s*(.+?)\s*$")
_SUPERSEDED_RE = re.compile(r"^Superseded by (SOP-\d{3})$", re.IGNORECASE)


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    status: str
    superseded_by: str | None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section_no: int
    section_title: str
    text: str
    content_hash: str


@dataclass(frozen=True)
class ParsedDoc:
    doc: Doc
    chunks: tuple[Chunk, ...]


def _parse_status(text: str) -> tuple[str, str | None]:
    cleaned = text.replace("*", "").strip()
    if cleaned.lower() == "active":
        return "active", None
    match = _SUPERSEDED_RE.match(cleaned)
    if match:
        return "superseded", match.group(1)
    raise ValueError(f"unrecognised doc status: {text!r}")


def _build_chunk(
    doc_id: str, section_no: int, section_title: str, body: str
) -> Chunk:
    text = f"## s{section_no} — {section_title}\n\n{body}".strip()
    return Chunk(
        chunk_id=f"{doc_id}#s{section_no}",
        doc_id=doc_id,
        section_no=section_no,
        section_title=section_title,
        text=text,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def parse_doc_file(path: Path) -> ParsedDoc:
    """Parse one SOP markdown file; raise ValueError on malformed input."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path.name}: empty document")
    title_match = _TITLE_RE.match(lines[0])
    if not title_match:
        raise ValueError(f"{path.name}: first line must be '# SOP-xxx — Title'")
    doc_id, title = title_match.group(1), title_match.group(2).strip()

    status_line: str | None = None
    sections: list[tuple[int, str, list[str]]] = []
    current_no: int | None = None
    current_title = ""
    current_body: list[str] = []

    for raw_line in lines[1:]:
        section_match = _SECTION_RE.match(raw_line)
        if section_match:
            if current_no is not None:
                sections.append((current_no, current_title, current_body))
            current_no = int(section_match.group(1))
            current_title = section_match.group(2).strip()
            current_body = []
            continue
        if raw_line.startswith("## "):
            raise ValueError(f"{path.name}: malformed section heading {raw_line!r}")
        if current_no is None:
            if raw_line.startswith("Status:"):
                status_line = raw_line[len("Status:") :]
            continue
        current_body.append(raw_line)

    if current_no is not None:
        sections.append((current_no, current_title, current_body))
    if status_line is None:
        raise ValueError(f"{path.name}: missing Status line")
    status, superseded_by = _parse_status(status_line)
    if not sections:
        raise ValueError(f"{path.name}: no sections found")

    seen: set[int] = set()
    chunks: list[Chunk] = []
    for section_no, section_title, body_lines in sections:
        if section_no in seen:
            raise ValueError(f"{path.name}: duplicate section s{section_no}")
        seen.add(section_no)
        body = "\n".join(body_lines).strip()
        if not body:
            raise ValueError(f"{path.name}: section s{section_no} is empty")
        chunks.append(_build_chunk(doc_id, section_no, section_title, body))

    return ParsedDoc(
        doc=Doc(doc_id=doc_id, title=title, status=status, superseded_by=superseded_by),
        chunks=tuple(chunks),
    )


def parse_docs_dir(docs_dir: Path) -> list[ParsedDoc]:
    """Parse every ``SOP-*.md`` file in ``docs_dir``, sorted by filename."""
    parsed: list[ParsedDoc] = []
    seen_ids: set[str] = set()
    for path in sorted(Path(docs_dir).glob("SOP-*.md")):
        doc = parse_doc_file(path)
        if doc.doc.doc_id in seen_ids:
            raise ValueError(f"duplicate doc_id {doc.doc.doc_id}")
        seen_ids.add(doc.doc.doc_id)
        parsed.append(doc)
    return parsed
