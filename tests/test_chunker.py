"""Tests for the recursive chunker."""
from src.ingest.chunker import (
    DEFAULT_SEPARATORS,
    _apply_overlap,
    _split_recursive,
    chunk_document,
)
from src.ingest.loaders import Document


def test_split_short_text_returns_single_piece():
    text = "Hello world...."
    out = _split_recursive(text, chunk_size=100, separators=DEFAULT_SEPARATORS)
    assert out == [text]


def test_split_respects_chunk_size_on_paragraph_boundaries():
    text = "Para one is here.\n\nPara two is here.\n\nPara three is here.\n\nPara four is here."
    out = _split_recursive(text, chunk_size=40, separators=DEFAULT_SEPARATORS)
    assert len(out) > 1
    assert all(len(p) <= 40 for p in out)


def test_split_falls_back_to_hard_cut_for_unbreakable_text():
    # No separators present — must hard-cut at chunk_size
    text = "x" * 100
    out = _split_recursive(text, chunk_size=30, separators=DEFAULT_SEPARATORS)
    assert all(len(p) <= 30 for p in out)
    assert "".join(out) == text  # content preserved exactly when hard-cutting


def test_overlap_prepends_previous_tail():
    chunks = ["AAAAAAAAAA", "BBBBBBBBBB", "CCCCCCCCCC"]
    out = _apply_overlap(chunks, overlap=3)
    assert out[0] == "AAAAAAAAAA"          # first chunk unchanged
    assert out[1].startswith("AAA ")       # tail of chunk 0 prepended to chunk 1
    assert out[2].startswith("BBB ")       # tail of chunk 1 prepended to chunk 2


def test_overlap_disabled_when_zero():
    chunks = ["AAA", "BBB"]
    assert _apply_overlap(chunks, overlap=0) == chunks


def test_chunk_document_assigns_unique_ids_and_propagates_metadata():
    doc = Document(
        text="abcdefghij " * 200,  # ~2200 chars, will produce several chunks
        source_id="TEST-001",
        metadata={"ticker": "TEST"},
    )
    chunks = chunk_document(doc, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_ids should be unique"
    assert all(c.source_id == "TEST-001" for c in chunks)
    assert all(c.metadata["ticker"] == "TEST" for c in chunks)
    assert chunks[0].metadata["chunk_index"] == 0
