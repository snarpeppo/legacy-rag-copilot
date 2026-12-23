"""Embedding cache and cosine retrieval over document chunks."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Protocol

import numpy as np

BATCH_SIZE = 32
NO_VECTORS_MESSAGE = "no chunk vectors available; run `copilot embed` first"
_VECTOR_DTYPE = np.dtype("<f4")


class RetrievalError(RuntimeError):
    """Raised when chunk vectors are missing, corrupt or incompatible."""


class Embedder(Protocol):
    """Minimal embedding interface shared by the live client and test fakes."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class EmbedStats:
    model: str
    total: int
    embedded: int
    skipped: int


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    doc_id: str
    section_no: int
    text: str
    score: float


def _pack_vector(values: list[float]) -> tuple[bytes, int]:
    try:
        array = np.asarray(values, dtype=_VECTOR_DTYPE)
    except (TypeError, ValueError) as exc:
        raise RetrievalError("embedder returned a non-numeric vector") from exc
    if array.ndim != 1 or array.size == 0:
        raise RetrievalError("embedder returned an empty or non-vector embedding")
    if not np.all(np.isfinite(array)):
        raise RetrievalError("embedder returned a non-finite vector value")
    return array.tobytes(), int(array.size)


def embed_chunks(
    conn: sqlite3.Connection,
    embedder: Embedder,
    *,
    model: str,
    force: bool = False,
) -> EmbedStats:
    """Embed chunks in batches of 32, skipping cached content hashes per model."""
    model_name = model.strip()
    if not model_name:
        raise ValueError("model must not be empty")

    chunks = conn.execute(
        "SELECT chunk_id, text, content_hash FROM chunks ORDER BY chunk_id"
    ).fetchall()
    total = len(chunks)
    if total == 0:
        return EmbedStats(model=model_name, total=0, embedded=0, skipped=0)

    existing = {
        row["chunk_id"]: (row["model"], row["content_hash"])
        for row in conn.execute(
            "SELECT chunk_id, model, content_hash FROM chunk_vectors"
        )
    }
    pending = []
    for chunk in chunks:
        cached = existing.get(chunk["chunk_id"])
        if (
            not force
            and cached is not None
            and cached[0] == model_name
            and cached[1] == chunk["content_hash"]
        ):
            continue
        pending.append(chunk)

    embedded = 0
    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start : start + BATCH_SIZE]
        batch_texts = [chunk["text"] for chunk in batch]
        vectors = embedder.embed(batch_texts)
        try:
            returned = len(vectors)
        except TypeError as exc:
            raise RetrievalError("embedder returned an invalid batch") from exc
        if returned != len(batch):
            raise RetrievalError(
                f"embedder returned {returned} vectors for {len(batch)} chunks"
            )

        rows = []
        batch_dim: int | None = None
        for chunk, vector in zip(batch, vectors, strict=True):
            try:
                values = list(vector)
            except TypeError as exc:
                raise RetrievalError("embedder returned a non-vector value") from exc
            blob, dim = _pack_vector(values)
            if batch_dim is None:
                batch_dim = dim
            elif dim != batch_dim:
                raise RetrievalError(
                    "embedder returned inconsistent vector dimensions in one batch"
                )
            rows.append(
                (
                    chunk["chunk_id"],
                    model_name,
                    dim,
                    blob,
                    chunk["content_hash"],
                )
            )
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO chunk_vectors "
                "(chunk_id, model, dim, vector, content_hash) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
        embedded += len(rows)

    return EmbedStats(
        model=model_name,
        total=total,
        embedded=embedded,
        skipped=total - embedded,
    )


def vector_count(conn: sqlite3.Connection) -> int:
    """Return the number of cached chunk vectors."""
    row = conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()
    return int(row[0])


def search_docs(
    conn: sqlite3.Connection,
    embedder: Embedder,
    query: str,
    *,
    k: int = 5,
) -> list[SearchHit]:
    """Return the top-k chunks by cosine similarity to the embedded query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must not be empty")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")

    rows = conn.execute(
        "SELECT c.chunk_id, c.doc_id, c.section_no, c.text, v.dim, v.vector "
        "FROM chunks c JOIN chunk_vectors v ON v.chunk_id = c.chunk_id "
        "ORDER BY c.chunk_id"
    ).fetchall()
    if not rows:
        raise RetrievalError(NO_VECTORS_MESSAGE)

    query_vectors = embedder.embed([query.strip()])
    if len(query_vectors) != 1:
        raise RetrievalError("embedder did not return exactly one query vector")
    try:
        query_vec = np.asarray(query_vectors[0], dtype=_VECTOR_DTYPE)
    except (TypeError, ValueError) as exc:
        raise RetrievalError("embedder returned a non-numeric query vector") from exc
    if query_vec.ndim != 1 or query_vec.size == 0:
        raise RetrievalError("embedder returned an empty or non-vector embedding")
    if not np.all(np.isfinite(query_vec)):
        raise RetrievalError("embedder returned a non-finite query vector")
    query_dim = int(query_vec.size)

    matrix_rows = []
    for row in rows:
        dim = int(row["dim"])
        if dim != query_dim:
            raise RetrievalError(
                f"embedding dimension mismatch: query has dimension {query_dim}, "
                f"chunk {row['chunk_id']} has dimension {dim}; rerun `copilot embed`"
            )
        blob = row["vector"]
        if len(blob) != dim * _VECTOR_DTYPE.itemsize:
            raise RetrievalError(
                f"corrupted vector blob for chunk {row['chunk_id']}"
            )
        matrix_rows.append(np.frombuffer(blob, dtype=_VECTOR_DTYPE))
    matrix = np.vstack(matrix_rows).astype(np.float32, copy=False)

    norms = np.linalg.norm(matrix, axis=1)
    query_norm = float(np.linalg.norm(query_vec))
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = (matrix @ query_vec) / (norms * query_norm)
    scores = np.where(np.isfinite(scores), scores, 0.0)

    order = sorted(
        range(len(rows)),
        key=lambda index: (-float(scores[index]), rows[index]["chunk_id"]),
    )[:k]
    return [
        SearchHit(
            chunk_id=rows[index]["chunk_id"],
            doc_id=rows[index]["doc_id"],
            section_no=int(rows[index]["section_no"]),
            text=rows[index]["text"],
            score=float(scores[index]),
        )
        for index in order
    ]
