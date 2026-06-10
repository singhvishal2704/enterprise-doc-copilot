"""Tests for citation extraction and prompt formatting."""
from src.generation.llm import _extract_cited_indices
from src.generation.prompts import build_user_message, format_context
from src.retrieval.vectorstore import Hit


def _hit(idx: int, source: str = "AAPL-10-K") -> Hit:
    return Hit(
        chunk_id=f"id-{idx}",
        text=f"Chunk content {idx}",
        source_id=source,
        score=0.7,
        metadata={},
    )


# ---------- format_context ----------

def test_format_context_numbers_hits_starting_at_one():
    out = format_context([_hit(0), _hit(1)])
    assert "[1]" in out
    assert "[2]" in out
    assert "[3]" not in out


def test_format_context_includes_source_ids():
    out = format_context([_hit(0, source="TSLA-10-K-123")])
    assert "TSLA-10-K-123" in out


def test_format_context_empty():
    out = format_context([])
    assert out  # something non-empty so the prompt isn't malformed


# ---------- build_user_message ----------

def test_build_user_message_contains_query_and_context_header():
    msg = build_user_message("What is X?", [_hit(0)])
    assert "What is X?" in msg
    assert "Context:" in msg
    assert "Question:" in msg


# ---------- _extract_cited_indices ----------

def test_extract_simple_citations():
    text = "The answer is foo [1] and bar [3]."
    assert _extract_cited_indices(text, n_sources=5) == [1, 3]


def test_extract_handles_adjacent_citations():
    text = "Both Apple and Microsoft report this [1][2]."
    assert _extract_cited_indices(text, n_sources=5) == [1, 2]


def test_extract_deduplicates():
    text = "Foo [1] and [1] again, plus [2]."
    assert _extract_cited_indices(text, n_sources=5) == [1, 2]


def test_extract_ignores_out_of_range():
    text = "Bogus [99] but valid [2]."
    assert _extract_cited_indices(text, n_sources=5) == [2]


def test_extract_ignores_non_numeric_brackets():
    text = "Not a citation: [abc] or [1.5]. But [2] is."
    assert _extract_cited_indices(text, n_sources=5) == [2]


def test_extract_no_citations_returns_empty():
    assert _extract_cited_indices("Plain text with no citations.", n_sources=5) == []
