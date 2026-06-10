"""Chunking.

Recursive character splitter: try the largest natural boundary first
(paragraph break), then fall back to finer ones (newline, sentence, word,
character) only if a chunk would otherwise exceed `chunk_size`. After
splitting, prepend `chunk_overlap` chars of context from the previous chunk
to the next so facts straddling boundaries still survive in at least one.

`chunk_size` is a soft target measured in characters, not tokens. With our
bge-base embedder (512 token limit), keep chunks safely under ~1600 chars.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.ingest.loaders import Document


@dataclass
class Chunk:
    """A retrievable piece of a document."""
    text: str
    chunk_id: str          # e.g. "AAPL-10-K-...-0042"
    source_id: str         # parent document
    metadata: dict[str, Any] = field(default_factory=dict)


# Tried in order. Larger semantic units first; "" is the hard-cut fallback.
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_recursive(
    text: str,
    chunk_size: int,
    separators: list[str],
) -> list[str]:
    """Split text into pieces of at most `chunk_size` chars, recursively."""
    if len(text) <= chunk_size:
        return [text]

    if not separators or separators[0] == "":
        # Hard cut: no more separators to try, slice by character count
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, *rest = separators
    splits = text.split(sep)

    out: list[str] = []
    buf = ""
    for piece in splits:
        candidate = (buf + sep + piece) if buf else piece
        if len(candidate) <= chunk_size:
            buf = candidate
            continue
        # candidate would overflow: flush buf, decide what to do with piece
        if buf:
            out.append(buf)
            buf = ""
        if len(piece) > chunk_size:
            # piece alone is too large — recurse with a finer separator
            out.extend(_split_recursive(piece, chunk_size, rest))
        else:
            buf = piece
    if buf:
        out.append(buf)
    return out


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    """Prepend the last `overlap` chars of each chunk to the start of the next."""
    if overlap <= 0 or len(chunks) < 2:
        return chunks
    out = [chunks[0]]
    for prev, curr in zip(chunks, chunks[1:]):
        tail = prev[-overlap:] if len(prev) > overlap else prev
        out.append(tail + " " + curr)
    return out


def chunk_document(
    doc: Document,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Split a Document into Chunks, preserving source metadata."""
    pieces = _split_recursive(doc.text, chunk_size, DEFAULT_SEPARATORS)
    pieces = _apply_overlap(pieces, chunk_overlap)

    return [
        Chunk(
            text=piece,
            chunk_id=f"{doc.source_id}-{i:04d}",
            source_id=doc.source_id,
            metadata={**doc.metadata, "chunk_index": i, "char_count": len(piece)},
        )
        for i, piece in enumerate(pieces)
    ]


def chunk_all(
    docs: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk every document in `docs`."""
    result: list[Chunk] = []
    for doc in docs:
        result.extend(chunk_document(doc, chunk_size, chunk_overlap))
    return result


if __name__ == "__main__":
    # Smoke test: `python -m src.ingest.chunker` from project root
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from src.config import RAW_DIR, CHUNK_SIZE, CHUNK_OVERLAP  # noqa: E402
    from src.ingest.loaders import load_all  # noqa: E402

    docs = load_all(RAW_DIR)
    if not docs:
        print(f"No filings found in {RAW_DIR}.")
        print("Run `python scripts/download_data.py` first.")
        sys.exit(1)

    chunks = chunk_all(docs, CHUNK_SIZE, CHUNK_OVERLAP)
    sizes = [len(c.text) for c in chunks]
    print(f"Produced {len(chunks):,} chunks from {len(docs)} document(s)")
    print(f"Chunk sizes: min={min(sizes)}, avg={sum(sizes) // len(sizes)}, max={max(sizes)}\n")

    # Show first 3 and a middle one so you can eyeball quality
    samples = chunks[:3] + ([chunks[len(chunks) // 2]] if len(chunks) > 3 else [])
    for c in samples:
        print(f"--- {c.chunk_id} ({len(c.text)} chars) ---")
        print(c.text[:400].replace("\n", " "))
        print("...\n")
