"""Download 10-K filings from SEC EDGAR for our sample corpus.

The SEC requires identification (name + email) in the User-Agent header
of any automated request. We pull these from environment variables; set
them in your .env file.

Run from the project root:
    python scripts/download_data.py
"""
from pathlib import Path
import sys

# Allow `from src.config import ...` when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sec_edgar_downloader import Downloader  # noqa: E402

from src.config import RAW_DIR, SEC_USER_NAME, SEC_USER_EMAIL  # noqa: E402

# Companies to download. Add or change tickers freely.
COMPANIES = ["AAPL", "MSFT", "TSLA"]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading 10-Ks to: {RAW_DIR}")
    print(f"SEC identification: {SEC_USER_NAME} <{SEC_USER_EMAIL}>\n")

    dl = Downloader(SEC_USER_NAME, SEC_USER_EMAIL, str(RAW_DIR))

    for ticker in COMPANIES:
        print(f"  → {ticker}: fetching latest 10-K ...")
        dl.get("10-K", ticker, limit=1)

    print("\nDone. Filings saved under:")
    print(f"  {RAW_DIR}/sec-edgar-filings/<TICKER>/10-K/<accession>/")
    print("\nEach filing's main document is `primary-document.html`.")
    print("The loader (next step) will discover these recursively.")


if __name__ == "__main__":
    main()
