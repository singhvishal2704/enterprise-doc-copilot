"""Run the golden set against the pipeline and report metrics.

Run from project root:
    python evals/run_eval.py

Reports three Phase 1 metrics:
  1. Retrieval recall — for factual/cross-doc questions, did we retrieve
     at least one chunk from the expected source(s)?
  2. Refusal accuracy — for refusal questions, did the model actually refuse?
     For factual questions, did it avoid refusing?
  3. Citation rate — for non-refused answers, did the model cite anything?

Writes detailed per-question results to evals/results.jsonl for inspection.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline  # noqa: E402
from src.retrieval.vectorstore import Hit  # noqa: E402

GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.jsonl"
RESULTS_PATH = Path(__file__).parent / "results.jsonl"

# Substring used to detect refusal. Match the exact phrase from the system
# prompt; lowercase for case-insensitive compare.
REFUSAL_PHRASE = "i don't have enough information"


def load_golden_set(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def check_retrieval(
    hits: list[Hit],
    expected_sources: list[str],
    match_mode: str,
) -> bool | None:
    """Did retrieval surface a chunk from each expected source prefix?

    Returns None when expected_sources is empty (not applicable).
    """
    if not expected_sources:
        return None
    matches = [
        any(hit.source_id.startswith(exp) for hit in hits)
        for exp in expected_sources
    ]
    return all(matches) if match_mode == "all" else any(matches)


def evaluate_one(pipe: RAGPipeline, entry: dict) -> dict[str, Any]:
    """Run one entry through the pipeline and return its result row."""
    answer = pipe.query(entry["question"])
    refused = REFUSAL_PHRASE in answer.text.lower()

    retrieval_hit = check_retrieval(
        answer.sources,
        entry.get("expected_sources", []),
        entry.get("match_mode", "any"),
    )

    if entry.get("must_refuse"):
        refusal_correct = refused
    elif entry.get("must_not_refuse"):
        refusal_correct = not refused
    else:
        refusal_correct = None

    has_citations = len(answer.cited_indices) > 0

    return {
        "id": entry["id"],
        "category": entry["category"],
        "question": entry["question"],
        "refused": refused,
        "retrieval_hit": retrieval_hit,
        "refusal_correct": refusal_correct,
        "has_citations": has_citations,
        "n_cited": len(answer.cited_indices),
        "answer": answer.text,
        "retrieved_source_ids": [h.source_id for h in answer.sources],
    }


def _fmt(x: bool | None) -> str:
    if x is None:
        return " - "
    return " ✓ " if x else " ✗ "


def _pct(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator}/{denominator} ({100 * numerator / denominator:.0f}%)"


def main(limit: int | None = None) -> None:
    golden = load_golden_set(GOLDEN_SET_PATH)
    if limit:
        golden = golden[:limit]
    print(f"Running {len(golden)} eval cases against the pipeline...\n")

    pipe = RAGPipeline()
    if pipe.store.count() == 0:
        print("Index is empty. Run `python scripts/ingest.py` first.")
        sys.exit(1)

    results: list[dict] = []
    t0 = time.time()
    for entry in golden:
        try:
            r = evaluate_one(pipe, entry)
        except Exception as e:
            print(f"  [{entry['id']}] ERROR: {e}")
            continue
        results.append(r)
        print(
            f"  [{entry['id']:<20}] "
            f"retrieval{_fmt(r['retrieval_hit'])} "
            f"refusal{_fmt(r['refusal_correct'])} "
            f"cited{_fmt(r['has_citations'] if not r['refused'] else None)} "
            f"({r['category']})"
        )
    elapsed = time.time() - t0

    # Save per-question results
    with open(RESULTS_PATH, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Aggregate
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)

    # Retrieval recall (only where applicable)
    applicable = [r for r in results if r["retrieval_hit"] is not None]
    retrieval_hits = sum(1 for r in applicable if r["retrieval_hit"])
    print(f"Retrieval recall:    {_pct(retrieval_hits, len(applicable))}")

    # Refusal accuracy
    refusal_applicable = [r for r in results if r["refusal_correct"] is not None]
    refusal_correct = sum(1 for r in refusal_applicable if r["refusal_correct"])
    print(f"Refusal accuracy:    {_pct(refusal_correct, len(refusal_applicable))}")

    # Citation rate on non-refused answers
    non_refused = [r for r in results if not r["refused"]]
    cited = sum(1 for r in non_refused if r["has_citations"])
    print(f"Citation rate:       {_pct(cited, len(non_refused))}  (of non-refused)")

    print("\nBy category:")
    for cat, rows in sorted(by_cat.items()):
        ret_app = [r for r in rows if r["retrieval_hit"] is not None]
        ret_hits = sum(1 for r in ret_app if r["retrieval_hit"])
        ref_app = [r for r in rows if r["refusal_correct"] is not None]
        ref_correct = sum(1 for r in ref_app if r["refusal_correct"])
        print(
            f"  {cat:<12} "
            f"n={len(rows):<3} "
            f"retrieval={_pct(ret_hits, len(ret_app))}  "
            f"refusal={_pct(ref_correct, len(ref_app))}"
        )

    print(f"\nElapsed: {elapsed:.1f}s  ({elapsed / len(results):.1f}s per case)")
    print(f"Details: {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Run only the first N cases (useful for quick iteration).",
    )
    args = parser.parse_args()
    main(limit=args.limit)
