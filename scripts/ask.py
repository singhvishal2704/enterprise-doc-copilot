"""End-to-end RAG: ask a question, get a cited answer.

Usage:
    python scripts/ask.py "What are Tesla's main supply chain risks?"
    python scripts/ask.py "Compare Apple and Microsoft R&D spending" -k 8
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline  # noqa: E402


def main(question: str, k: int) -> None:
    print(f"Question: {question}\n")
    print("Loading pipeline ...")
    t0 = time.time()
    pipe = RAGPipeline(top_k=k)
    print(f"  → loaded in {time.time() - t0:.1f}s\n")

    if pipe.store.count() == 0:
        print("Index is empty. Run `python scripts/ingest.py` first.")
        sys.exit(1)

    print("Retrieving + generating ...")
    t0 = time.time()
    answer = pipe.query(question)
    print(f"  → done in {time.time() - t0:.1f}s\n")

    print("=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(answer.text)
    print()

    print("=" * 70)
    cited_str = ", ".join(f"[{i}]" for i in answer.cited_indices) or "none"
    print(f"SOURCES   (cited: {cited_str})")
    print("=" * 70)
    for i, hit in enumerate(answer.sources, start=1):
        mark = "✓" if i in answer.cited_indices else " "
        preview = hit.text[:220].replace("\n", " ")
        print(f"{mark} [{i}] score={hit.score:+.3f}  source={hit.source_id}")
        print(f"     {preview}{'...' if len(hit.text) > 220 else ''}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="The question to ask.")
    parser.add_argument(
        "-k", "--top_k",
        type=int,
        default=5,
        help="Number of chunks to retrieve as context (default: 5).",
    )
    args = parser.parse_args()
    main(args.question, args.top_k)
