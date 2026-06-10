"""Vector store wrapper.

Persists chunks with their pre-computed embeddings in a local Chroma collection.
We pass `embedding_function=None` because our `Embedder` class owns the model;
Chroma here is purely a vector index + key-value store.

Distance metric is cosine, set at collection creation. Our embeddings are
L2-normalized, so the score (1 − cosine_distance) lives in [0, 1] with 1.0
meaning identical direction.

Note: `metadata={"hnsw:space": ...}` is only applied when a collection is
first created. To switch metrics on an existing collection, call `clear()`
or delete the persist directory.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from src.ingest.chunker import Chunk


@dataclass
class Hit:
    """One retrieval result."""
    chunk_id: str
    text: str
    source_id: str
    score: float                # cosine similarity; higher = more relevant
    metadata: dict[str, Any]


class VectorStore:
    """Persistent Chroma collection for retrieval."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str,
        distance: str = "cosine",
    ):
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": distance},
            embedding_function=None,   # we supply embeddings explicitly
        )

    def count(self) -> int:
        """Number of chunks currently in the collection."""
        return self._collection.count()

    def add(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        batch_size: int = 500,
    ) -> None:
        """Upsert chunks with their pre-computed embeddings.

        Idempotent — re-adding a chunk with the same chunk_id replaces it.
        """
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({embeddings.shape[0]}) "
                "must have the same length"
            )

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=embeddings[i:i + batch_size].tolist(),
                documents=[c.text for c in batch],
                metadatas=[{**c.metadata, "source_id": c.source_id} for c in batch],
            )

    def query(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
    ) -> list[Hit]:
        """Return the top-k most similar chunks."""
        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        hits: list[Hit] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            meta = dict(meta) if meta else {}
            hits.append(Hit(
                chunk_id=chunk_id,
                text=doc,
                source_id=meta.get("source_id", ""),
                score=1.0 - float(dist),     # cosine distance → similarity
                metadata=meta,
            ))
        return hits

    def clear(self) -> None:
        """Drop and recreate the collection (irreversible)."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )


if __name__ == "__main__":
    # Smoke test with synthetic embeddings — does not require a real index
    import sys
    import tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    with tempfile.TemporaryDirectory() as tmp:
        vs = VectorStore(Path(tmp), "smoketest")

        chunks = [
            Chunk(text=f"Chunk number {i}", chunk_id=f"c-{i}",
                  source_id="DOC1", metadata={"chunk_index": i})
            for i in range(4)
        ]
        # 4 random unit vectors
        rng = np.random.default_rng(42)
        embs = rng.standard_normal((4, 8)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)

        vs.add(chunks, embs)
        print(f"Added 4 chunks. Collection count = {vs.count()}")

        hits = vs.query(embs[2], k=3)
        print(f"\nQuery with embedding[2] should return c-2 as top-1:")
        for h in hits:
            print(f"  score={h.score:+.3f}  id={h.chunk_id}  text={h.text!r}")

        assert hits[0].chunk_id == "c-2", "Top-1 should be the chunk we queried with"
        print("\n✓ Smoke test passed.")
