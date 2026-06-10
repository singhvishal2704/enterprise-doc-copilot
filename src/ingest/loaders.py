"""Document loaders.

Phase 1 supports SEC EDGAR HTML filings. Each filing becomes a single
`Document`; the chunker downstream splits it into retrievable pieces.

The EDGAR downloader writes files at:
    <RAW_DIR>/sec-edgar-filings/<TICKER>/<FORM>/<ACCESSION>/primary-document.html

What we DON'T do in Phase 1 (deferred to Phase 2):
  * Section detection ("Item 1A. Risk Factors", etc.)
  * Table-structure preservation (tables come through as flat text)
  * PDF support
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup


@dataclass
class Document:
    """A single source document, pre-chunking.

    Attributes:
        text: Cleaned plain text of the document.
        source_id: Short, human-readable identifier
            (e.g. "AAPL-10-K-0000320193-24-000123").
        metadata: Anything else worth tracking — ticker, form type, etc.
    """
    text: str
    source_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _clean_text(text: str) -> str:
    """Normalize whitespace and odd unicode that HTML extraction leaves behind."""
    # Non-breaking and zero-width spaces show up everywhere in SEC HTML
    text = text.replace("\xa0", " ").replace("\u200b", "")
    # Collapse runs of inline whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # Trim each line, then collapse 3+ blank lines into a single paragraph break
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_html_filing(html_path: Path) -> Document:
    """Parse one SEC HTML filing into a Document.

    Metadata (ticker, form, accession) is read from the directory layout:
        .../sec-edgar-filings/<TICKER>/<FORM>/<ACCESSION>/primary-document.html
    """
    raw_html = html_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw_html, "lxml")

    # Drop tags whose contents aren't human-readable prose
    for tag in soup(["script", "style"]):
        tag.decompose()

    # `separator="\n"` preserves block boundaries between elements
    text = soup.get_text(separator="\n")
    text = _clean_text(text)

    # Pull metadata from the path: .../<TICKER>/<FORM>/<ACCESSION>/primary-document.html
    parts = html_path.parts
    try:
        accession = parts[-2]
        form = parts[-3]
        ticker = parts[-4]
    except IndexError:
        ticker, form, accession = "UNKNOWN", "UNKNOWN", html_path.parent.name

    source_id = f"{ticker}-{form}-{accession}"
    return Document(
        text=text,
        source_id=source_id,
        metadata={
            "ticker": ticker,
            "form": form,
            "accession": accession,
            "file_path": str(html_path),
            "char_count": len(text),
        },
    )


def discover_filings(raw_dir: Path) -> list[Path]:
    """Find all primary-document.html files under raw_dir."""
    if not raw_dir.exists():
        return []
    return sorted(raw_dir.rglob("primary-document.html"))


def load_all(raw_dir: Path) -> list[Document]:
    """Load every filing found under raw_dir."""
    return [load_html_filing(p) for p in discover_filings(raw_dir)]


if __name__ == "__main__":
    # Smoke test: `python -m src.ingest.loaders` from project root
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import RAW_DIR  # noqa: E402

    docs = load_all(RAW_DIR)
    if not docs:
        print(f"No filings found in {RAW_DIR}.")
        print("Run `python scripts/download_data.py` first.")
        sys.exit(1)

    print(f"Loaded {len(docs)} filing(s) from {RAW_DIR}\n")
    for d in docs:
        preview = d.text[:300].replace("\n", " ")
        print(f"=== {d.source_id} ===")
        print(f"  ticker:  {d.metadata['ticker']}")
        print(f"  chars:   {d.metadata['char_count']:,}")
        print(f"  preview: {preview}...")
        print()
