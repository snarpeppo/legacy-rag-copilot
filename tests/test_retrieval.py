"""Tests for embedding cache, cosine search and retrieval errors."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from copilot.config import Settings
from copilot.ingest.pipeline import ingest
from copilot.store.db import connect, init_db
from copilot.store.retrieval import (
    BATCH_SIZE,
    EmbedStats,
    RetrievalError,
    embed_chunks,
    search_docs,
    vector_count,
)
from tests.conftest import FakeEmbedder


def _make_chunks_db(tmp_path: Path, texts: list[str]) -> sqlite3.Connection:
    path = tmp_path / "chunks.sqlite3"
    init_db(path)
    conn = connect(path)
    for index, text in enumerate(texts, start=1):
        conn.execute(
            "INSERT INTO chunks "
            "(chunk_id, doc_id, section_no, section_title, text, content_hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                f"DOC#s{index}",
                "DOC",
                index,
                f"Section {index}",
                text,
                hashlib.sha256(text.encode("utf-8")).hexdigest(),
            ),
        )
    conn.commit()
    return conn


def _expected_vector(text: str) -> list[float]:
    return FakeEmbedder().embed([text])[0]


def test_embed_chunks_batches_and_stores_float32(tmp_path: Path) -> None:
    texts = [f"chunk {index} about topic {index % 5}" for index in range(1, 71)]
    conn = _make_chunks_db(tmp_path, texts)
    embedder = FakeEmbedder()
    try:
        stats = embed_chunks(conn, embedder, model="fake-1")

        assert stats == EmbedStats(model="fake-1", total=70, embedded=70, skipped=0)
        assert len(embedder.calls) == 3
        assert [len(call) for call in embedder.calls] == [BATCH_SIZE, BATCH_SIZE, 6]
        assert vector_count(conn) == 70

        rows = conn.execute(
            "SELECT chunk_id, model, dim, vector, content_hash "
            "FROM chunk_vectors ORDER BY chunk_id"
        ).fetchall()
        assert len(rows) == 70
        first = rows[0]
        assert first["chunk_id"] == "DOC#s1"
        assert first["model"] == "fake-1"
        assert first["dim"] == 64
        assert len(first["vector"]) == 64 * 4
        decoded = np.frombuffer(first["vector"], dtype="<f4")
        np.testing.assert_allclose(
            decoded,
            np.asarray(_expected_vector(texts[0]), dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        expected_hash = hashlib.sha256(texts[0].encode("utf-8")).hexdigest()
        assert first["content_hash"] == expected_hash
    finally:
        conn.close()


def test_embed_chunks_cache_skips_unchanged_and_force_reembeds(
    tmp_path: Path,
) -> None:
    texts = [f"cached chunk {index}" for index in range(1, 6)]
    conn = _make_chunks_db(tmp_path, texts)
    embedder = FakeEmbedder()
    try:
        first = embed_chunks(conn, embedder, model="fake-1")
        assert first == EmbedStats(model="fake-1", total=5, embedded=5, skipped=0)
        assert embedder.embedded_texts == 5

        second = embed_chunks(conn, embedder, model="fake-1")
        assert second == EmbedStats(model="fake-1", total=5, embedded=0, skipped=5)
        assert embedder.embedded_texts == 5
        assert len(embedder.calls) == 1

        forced = embed_chunks(conn, embedder, model="fake-1", force=True)
        assert forced == EmbedStats(model="fake-1", total=5, embedded=5, skipped=0)
        assert embedder.embedded_texts == 10
        assert len(embedder.calls) == 2

        # Changing a chunk text/hash invalidates only that chunk's cache entry.
        new_text = "changed chunk 3"
        conn.execute(
            "UPDATE chunks SET text = ?, content_hash = ? WHERE chunk_id = 'DOC#s3'",
            (new_text, hashlib.sha256(new_text.encode("utf-8")).hexdigest()),
        )
        conn.commit()
        changed = embed_chunks(conn, embedder, model="fake-1")
        assert changed == EmbedStats(model="fake-1", total=5, embedded=1, skipped=4)
        assert embedder.calls[-1] == [new_text]
        row = conn.execute(
            "SELECT content_hash FROM chunk_vectors WHERE chunk_id = 'DOC#s3'"
        ).fetchone()
        assert row["content_hash"] == hashlib.sha256(new_text.encode("utf-8")).hexdigest()

        # A different model re-embeds every chunk instead of reusing old vectors.
        other_model = embed_chunks(conn, embedder, model="fake-2")
        assert other_model == EmbedStats(model="fake-2", total=5, embedded=5, skipped=0)
        models = {
            row["model"]
            for row in conn.execute("SELECT model FROM chunk_vectors")
        }
        assert models == {"fake-2"}
    finally:
        conn.close()


class _FixedEmbedder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.mapping[text] for text in texts]


def test_search_docs_cosine_math_and_ordering(tmp_path: Path) -> None:
    conn = _make_chunks_db(tmp_path, ["a", "b", "c", "d"])
    embedder = _FixedEmbedder(
        {
            "a": [1.0, 0.0],
            "b": [0.0, 1.0],
            "c": [1.0, 1.0],
            "d": [-1.0, 0.0],
            "q": [1.0, 0.0],
        }
    )
    try:
        embed_chunks(conn, embedder, model="fixed")
        hits = search_docs(conn, embedder, "q", k=3)

        assert [hit.chunk_id for hit in hits] == ["DOC#s1", "DOC#s3", "DOC#s2"]
        assert [hit.score for hit in hits] == pytest.approx([1.0, 2**-0.5, 0.0])
        assert hits[0].doc_id == "DOC"
        assert hits[0].section_no == 1
        assert hits[0].text == "a"
        assert hits[1].text == "c"

        all_hits = search_docs(conn, embedder, "q", k=10)
        assert len(all_hits) == 4
        assert all_hits[-1].chunk_id == "DOC#s4"
        assert all_hits[-1].score == pytest.approx(-1.0)

        with pytest.raises(ValueError, match="k must be"):
            search_docs(conn, embedder, "q", k=0)
        with pytest.raises(ValueError, match="query"):
            search_docs(conn, embedder, "   ", k=2)
    finally:
        conn.close()


def test_search_docs_zero_vectors_score_zero(tmp_path: Path) -> None:
    conn = _make_chunks_db(tmp_path, ["a", "b"])
    embedder = _FixedEmbedder(
        {"a": [0.0, 0.0], "b": [1.0, 0.0], "q": [1.0, 0.0]}
    )
    try:
        embed_chunks(conn, embedder, model="fixed")
        hits = search_docs(conn, embedder, "q", k=2)
        assert [hit.chunk_id for hit in hits] == ["DOC#s2", "DOC#s1"]
        assert hits[1].score == 0.0
    finally:
        conn.close()


def test_search_docs_without_vectors_raises_clear_error(
    tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    conn = _make_chunks_db(tmp_path, ["a", "b"])
    try:
        with pytest.raises(RetrievalError, match="copilot embed"):
            search_docs(conn, fake_embedder, "anything")
        assert fake_embedder.calls == []
    finally:
        conn.close()


def test_search_docs_dimension_mismatch_raises(tmp_path: Path) -> None:
    conn = _make_chunks_db(tmp_path, ["a"])
    embedder = _FixedEmbedder({"a": [1.0, 0.0], "q": [1.0, 0.0]})
    try:
        embed_chunks(conn, embedder, model="fixed")
        with pytest.raises(RetrievalError, match="dimension mismatch"):
            search_docs(conn, FakeEmbedder(), "q")
    finally:
        conn.close()


def test_topic_query_hits_expected_doc_anchor(
    tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        database_path=tmp_path / "copilot.sqlite3",
    )
    ingest(42, settings)
    conn = connect(settings.database_path)
    try:
        stats = embed_chunks(conn, fake_embedder, model="fake-1")
        assert stats.total == 150
        hits = search_docs(
            conn,
            fake_embedder,
            "reorder point formula average daily demand lead time days safety stock",
            k=3,
        )
        assert hits[0].chunk_id == "SOP-003#s2"
        assert hits[0].doc_id == "SOP-003"
        assert "Reorder Point = (Average Daily Demand x Lead Time Days) + Safety Stock" in hits[0].text
        assert hits[0].score == pytest.approx(0.6555, abs=0.01)

        blocked = search_docs(
            conn, fake_embedder, "blocked obsolete stock write-down 90 days", k=1
        )
        assert blocked[0].chunk_id == "SOP-004#s5"
    finally:
        conn.close()
