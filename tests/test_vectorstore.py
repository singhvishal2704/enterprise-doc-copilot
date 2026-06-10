"""Tests for the Chroma-backed vector store."""
import numpy as np

from src.ingest.chunker import Chunk
from src.retrieval.vectorstore import VectorStore


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_add_and_query_roundtrip(tmp_path):
    vs = VectorStore(tmp_path / "chroma", "test_coll")

    chunks = [
        Chunk(
            text=f"chunk {i}",
            chunk_id=f"id-{i}",
            source_id="doc1",
            metadata={"chunk_index": i, "char_count": 7},
        )
        for i in range(5)
    ]
    rng = np.random.default_rng(0)
    embeddings = _normalize(rng.standard_normal((5, 16)).astype(np.float32))

    vs.add(chunks, embeddings)
    assert vs.count() == 5

    # Query with chunk 0's own embedding — it should be the top hit
    hits = vs.query(embeddings[0], k=3)
    assert len(hits) == 3
    assert hits[0].chunk_id == "id-0"
    assert hits[0].source_id == "doc1"
    assert hits[0].metadata["chunk_index"] == 0
    assert hits[0].score > 0.99           # cosine sim ≈ 1 for self


def test_upsert_does_not_duplicate(tmp_path):
    vs = VectorStore(tmp_path / "chroma", "test_coll")
    chunk = Chunk(text="hello", chunk_id="x", source_id="d", metadata={})
    emb = _normalize(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))

    vs.add([chunk], emb)
    vs.add([chunk], emb)        # same id again
    assert vs.count() == 1


def test_clear_resets_collection(tmp_path):
    vs = VectorStore(tmp_path / "chroma", "test_coll")
    chunk = Chunk(text="hi", chunk_id="x", source_id="d", metadata={})
    emb = _normalize(np.ones((1, 3), dtype=np.float32))

    vs.add([chunk], emb)
    assert vs.count() == 1

    vs.clear()
    assert vs.count() == 0


def test_mismatched_lengths_raise(tmp_path):
    vs = VectorStore(tmp_path / "chroma", "test_coll")
    chunks = [Chunk(text="a", chunk_id="a", source_id="d", metadata={})]
    embs = _normalize(np.ones((2, 3), dtype=np.float32))   # 2 vectors for 1 chunk

    try:
        vs.add(chunks, embs)
    except ValueError:
        return
    raise AssertionError("expected ValueError for length mismatch")
