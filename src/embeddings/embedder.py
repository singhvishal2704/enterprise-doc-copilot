"""Embedding generation.

Wraps `sentence-transformers` to embed text with BAAI/bge-base-en-v1.5
(configurable). Two methods, because BGE-family models are trained
asymmetrically:

  * `embed_documents` — for chunks going into the vector store
  * `embed_query`     — for user queries; prepends the BGE retrieval prefix

That prefix is specific to BGE v1.5 English models. Other embedders
(OpenAI, voyage, e5) have their own conventions; if you swap models,
revisit this file.

Embeddings are L2-normalized, so cosine similarity = dot product.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_DEVICE, EMBEDDING_MODEL

# Required by BGE v1.5 English models for retrieval queries.
# See: https://huggingface.co/BAAI/bge-base-en-v1.5
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Thin wrapper around a SentenceTransformer model.

    The model is loaded lazily on first use, so importing this module
    is cheap — no 440 MB download triggered by `import`.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        device: str = EMBEDDING_DEVICE,
    ):
        self.model_name = model_name
        self.device = device
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-loaded sentence-transformer model."""
        if self._model is None:
            print(f"Loading embedding model: {self.model_name} on {self.device} ...")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            print(f"  → loaded. Embedding dim: {self._model.get_sentence_embedding_dimension()}")
        return self._model

    @property
    def dim(self) -> int:
        """Output embedding dimensionality."""
        return self.model.get_sentence_embedding_dimension()

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Embed a list of document chunks.

        Returns an array of shape (len(texts), dim). Vectors are L2-normalized.
        """
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 50,
            convert_to_numpy=True,
        )

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single user query. Returns a 1-D array of length `dim`.

        Prepends the BGE retrieval prefix — do NOT do this for documents.
        """
        prefixed = BGE_QUERY_PREFIX + text
        return self.model.encode(
            prefixed,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )


if __name__ == "__main__":
    # Smoke test: `python -m src.embeddings.embedder` from project root.
    # First run downloads the model (~440 MB); subsequent runs use the HF cache.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    emb = Embedder()

    docs = [
        "Apple reported record iPhone sales in the fourth quarter.",
        "The iPhone drove strong revenue growth this quarter for Apple.",
        "Tesla unveiled a new battery technology at its annual event.",
    ]

    print(f"\nModel:         {emb.model_name}")
    print(f"Embedding dim: {emb.dim}\n")

    doc_vecs = emb.embed_documents(docs)
    print(f"Doc embeddings shape: {doc_vecs.shape}")
    norms = np.linalg.norm(doc_vecs, axis=1)
    print(f"L2 norms: {norms.round(4)}   (should all be ~1.0)\n")

    query = "How were iPhone sales recently?"
    q_vec = emb.embed_query(query)
    print(f"Query shape: {q_vec.shape}\n")

    # Cosine sim = dot product when both are unit vectors
    sims = doc_vecs @ q_vec
    print(f"Query: {query!r}")
    for doc, sim in zip(docs, sims):
        print(f"  {sim:+.3f}  {doc}")
    print()
    print("Expected: docs 0 and 1 (iPhone) should score higher than doc 2 (Tesla).")
