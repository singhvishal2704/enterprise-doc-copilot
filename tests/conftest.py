"""Shared pytest configuration.

Adds the project root to sys.path so tests can do `from src.ingest.x import y`
regardless of where pytest is invoked from.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
