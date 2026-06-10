"""Streamlit chat UI for the RAG pipeline.

Run from project root:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable when run via `streamlit run app/streamlit_app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from src.pipeline import RAGPipeline  # noqa: E402

st.set_page_config(
    page_title="Enterprise Doc Copilot",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    """Load the pipeline once per session (embedding model is heavy)."""
    return RAGPipeline()


def render_sources(sources, cited_indices):
    """Render a sources panel: cited ones first, all with previews."""
    cited_set = set(cited_indices)
    cited_count = len(cited_set)
    with st.expander(
        f"Sources — {len(sources)} retrieved, {cited_count} cited",
        expanded=False,
    ):
        for i, hit in enumerate(sources, start=1):
            cited = i in cited_set
            icon = "✅" if cited else "▫️"
            st.markdown(
                f"**{icon} \\[{i}\\]** &nbsp; "
                f"score `{hit['score']:.3f}` &nbsp; · &nbsp; "
                f"source `{hit['source_id']}`"
            )
            preview = hit["text"][:600]
            if len(hit["text"]) > 600:
                preview += "..."
            st.text(preview)
            st.markdown("---")


# --- Sidebar ---
with st.sidebar:
    st.title("📄 Doc Copilot")
    st.caption("RAG over SEC filings — Phase 1 MVP")

    try:
        pipe = get_pipeline()
        n_chunks = pipe.store.count()
    except Exception as e:
        st.error(f"Pipeline failed to load: {e}")
        st.stop()

    st.metric("Chunks indexed", f"{n_chunks:,}")

    if n_chunks == 0:
        st.warning(
            "Index is empty. Run `python scripts/ingest.py` from the "
            "project root, then refresh."
        )

    st.markdown("---")
    top_k = st.slider(
        "Top-K chunks to retrieve",
        min_value=1,
        max_value=15,
        value=5,
        help="How many chunks the retriever passes to the LLM as context.",
    )

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption(f"LLM: `{pipe.llm.model if pipe._llm else 'lazy-load'}`")
    st.caption(f"Embedder: `{pipe.embedder.model_name}`")


# --- Conversation state ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Render history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"], msg.get("cited_indices", []))


# --- Input ---
if question := st.chat_input("Ask about the indexed filings..."):
    if n_chunks == 0:
        st.error("Index is empty — ingest documents first.")
        st.stop()

    # Echo the user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            try:
                answer = pipe.query(question, k=top_k)
            except Exception as e:
                st.error(f"Generation failed: {e}")
                st.stop()

        st.markdown(answer.text)

        # Serialize Hit objects for session_state (must be JSON-safe)
        sources_serializable = [
            {
                "text": h.text,
                "source_id": h.source_id,
                "score": h.score,
                "chunk_id": h.chunk_id,
            }
            for h in answer.sources
        ]
        render_sources(sources_serializable, answer.cited_indices)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer.text,
            "sources": sources_serializable,
            "cited_indices": answer.cited_indices,
        })
