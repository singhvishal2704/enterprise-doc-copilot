"""End-to-end ingestion: load → chunk → embed → index.

Run from the project root:
    python scripts/ingest.py

Idempotent: rerunning with the same source files will upsert (no duplicates).
Pass --clear to wipe the collection first.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (  # noqa: E402
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    RAW_DIR,
)
from src.embeddings.embedder import Embedder  # noqa: E402
from src.ingest.chunker import chunk_all  # noqa: E402
from src.ingest.loaders import load_all  # noqa: E402
from src.retrieval.vectorstore import VectorStore  # noqa: E402


def main(clear: bool = False) -> None:
    t0 = time.time()

    # --- 1. Load ---
    print("[1/4] Loading filings ...")
    docs = load_all(RAW_DIR)
    if not docs:
        print(f"      No filings in {RAW_DIR}.")
        print("      Run `python scripts/download_data.py` first.")
        sys.exit(1)
    print(f"      → {len(docs)} document(s)")
    for d in docs:
        print(f"        - {d.source_id}  ({d.metadata['char_count']:,} chars)")

    # --- 2. Chunk ---
    print(f"\n[2/4] Chunking (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}) ...")
    chunks = chunk_all(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"      → {len(chunks):,} chunks")

    # --- 3. Embed ---
    print("\n[3/4] Embedding chunks ...")
    embedder = Embedder()
    texts = [c.text for c in chunks]
    embeddings = embedder.embed_documents(texts)
    print(f"      → embeddings shape {embeddings.shape}")

    # --- 4. Index ---
    print(f"\n[4/4] Indexing into Chroma ({CHROMA_DIR}) ...")
    vs = VectorStore(CHROMA_DIR, COLLECTION_NAME)
    if clear:
        print("      (clearing existing collection first)")
        vs.clear()
    vs.add(chunks, embeddings)
    print(f"      → collection now contains {vs.count():,} chunks")

    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Wipe the existing collection before indexing.",
    )
    args = parser.parse_args()
    main(clear=args.clear)
