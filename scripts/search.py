"""Retrieval-only CLI — sanity check what the index returns for a query.

This script does NOT call the LLM. It's a way to see what the retriever
surfaces, so we can debug retrieval quality independently from generation.

Run from project root:
    python scripts/search.py "What are Tesla's main risks?"
    python scripts/search.py "Apple R&D spending" -k 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CHROMA_DIR, COLLECTION_NAME, TOP_K  # noqa: E402
from src.embeddings.embedder import Embedder  # noqa: E402
from src.retrieval.vectorstore import VectorStore  # noqa: E402


def main(query: str, k: int) -> None:
    embedder = Embedder()
    vs = VectorStore(CHROMA_DIR, COLLECTION_NAME)

    if vs.count() == 0:
        print(f"Collection {COLLECTION_NAME!r} is empty.")
        print("Run `python scripts/ingest.py` first.")
        sys.exit(1)

    q_vec = embedder.embed_query(query)
    hits = vs.query(q_vec, k=k)

    print(f"\nQuery: {query!r}")
    print(f"Index: {vs.count():,} chunks total | returning top {len(hits)}\n")

    for i, hit in enumerate(hits, 1):
        preview = hit.text[:400].replace("\n", " ")
        print(f"--- #{i}  score={hit.score:+.3f}  source={hit.source_id} ---")
        print(f"chunk_id: {hit.chunk_id}")
        print(f"text:     {preview}{'...' if len(hit.text) > 400 else ''}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Question or phrase to search for")
    parser.add_argument(
        "-k", "--top_k",
        type=int,
        default=TOP_K,
        help=f"Number of results to return (default: {TOP_K})",
    )
    args = parser.parse_args()
    main(args.query, args.top_k)
