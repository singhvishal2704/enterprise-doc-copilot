"""Central configuration for the RAG pipeline.

Every tunable knob lives here so we don't have magic numbers scattered
across the codebase. When you tune chunk sizes, swap embedding models,
or change retrieval k, do it here.
"""
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

# === Paths ===
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CHROMA_DIR = DATA_DIR / "chroma_db"

# === Embeddings ===
# bge-base is the sweet spot: ~440MB, strong on MTEB, runs on CPU.
# Drop to "BAAI/bge-small-en-v1.5" if RAM is tight.
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIM = 768
# "cpu" works everywhere; "mps" for Apple Silicon GPU; "cuda" for NVIDIA.
EMBEDDING_DEVICE = "cpu"

# === Chunking ===
# Characters, not tokens. ~1000 chars ≈ 250 tokens, well under bge's
# 512-token limit. Tune in Phase 2 once we have an eval set.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# === Retrieval ===
TOP_K = 5

# === LLM (Groq) ===
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.2          # low → factual, less hallucination
LLM_MAX_TOKENS = 1024

# === Vector store ===
COLLECTION_NAME = "enterprise_docs"

# === SEC EDGAR (data download) ===
SEC_USER_NAME = os.getenv("SEC_USER_NAME", "Anonymous Researcher")
SEC_USER_EMAIL = os.getenv("SEC_USER_EMAIL", "researcher@example.com")
