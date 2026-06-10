"""High-level RAG pipeline: query → retrieve → generate.

This is the public API of the system. The CLI and (later) the Streamlit
UI both import `RAGPipeline` from here.

Design note: the LLM client is lazy-loaded, so you can use `pipeline.retrieve()`
for retrieval-only debugging without a valid Groq API key.
"""
from __future__ import annotations

from pathlib import Path

from src.config import CHROMA_DIR, COLLECTION_NAME, TOP_K
from src.embeddings.embedder import Embedder
from src.generation.llm import Answer, LLMClient
from src.retrieval.vectorstore import Hit, VectorStore


class RAGPipeline:
    """Bundles embedder, vector store, and LLM into one queryable object.

    Construction loads the embedding model (slow on first call due to HF
    download; fast thereafter). The LLM client is lazy-loaded on first
    `query()` call, so retrieval-only flows don't require a Groq key.
    """

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        top_k: int = TOP_K,
    ):
        self.embedder = Embedder()
        self.store = VectorStore(persist_dir, collection_name)
        self.top_k = top_k
        self._llm: LLMClient | None = None

    @property
    def llm(self) -> LLMClient:
        """Lazy-loaded LLM client. Raises if GROQ_API_KEY is missing."""
        if self._llm is None:
            self._llm = LLMClient()
        return self._llm

    def retrieve(self, question: str, k: int | None = None) -> list[Hit]:
        """Retrieve top-k chunks for a question. Does not call the LLM."""
        k = k or self.top_k
        q_vec = self.embedder.embed_query(question)
        return self.store.query(q_vec, k=k)

    def query(self, question: str, k: int | None = None) -> Answer:
        """Run the full retrieve-and-generate loop."""
        hits = self.retrieve(question, k=k)
        return self.llm.generate(question, hits)
