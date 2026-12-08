# Enterprise Document Copilot

A learning-focused RAG (Retrieval-Augmented Generation) system for querying
enterprise documents like SEC filings.

## Stack

- **Embeddings:** `BAAI/bge-base-en-v1.5` (local, via `sentence-transformers`)
- **Vector DB:** Chroma (local persistent storage)
- **LLM:** Llama 3.3 70B via [Groq](https://console.groq.com) (free)
- **UI:** Streamlit

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate         # macOS / Linux
   # .venv\Scripts\activate          # Windows
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Get a free Groq API key at https://console.groq.com, then:

   ```bash
   cp .env.example .env
   # Open .env and paste your GROQ_API_KEY
   ```

4. Download sample data (3 recent 10-Ks: Apple, Microsoft, Tesla):

   ```bash
   python scripts/download_data.py
   ```

## Project Structure

```
src/
├── config.py            # central config: paths, models, chunk sizes
├── ingest/              # load and chunk documents
├── embeddings/          # sentence-transformers wrapper
├── retrieval/           # Chroma vector store + top-k search
├── generation/          # LLM calls + citation prompt
└── pipeline.py          # ties it all together

scripts/
├── download_data.py     # pull 10-Ks from SEC EDGAR
└── ingest.py            # (later) one-shot index build

app/
└── streamlit_app.py     # (later) chat UI

evals/
└── golden_set.jsonl     # (later) hand-built eval set
```

## Build Phases

- **Phase 1 (current):** MVP — ingest 10-Ks, retrieve, answer with citations
- **Phase 2:** More doc types, smarter chunking, eval harness
- **Phase 3:** Hybrid retrieval (BM25 + vector), reranking, query rewriting
- **Phase 4:** Auth, async ingestion, deployment
