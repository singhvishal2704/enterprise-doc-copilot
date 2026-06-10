"""Prompt templates and context formatting for the generator.

Prompts live in their own module so they're easy to iterate on without
touching the LLM client. When you're tuning behaviour (citation style,
refusal, tone, length), this is the file to edit.
"""
from __future__ import annotations

from src.retrieval.vectorstore import Hit


SYSTEM_PROMPT = """You are an assistant that answers questions about enterprise documents (SEC filings, internal docs, etc.). You ground every answer in the provided context.

Rules:
1. Use ONLY the context below to answer. Do not use outside knowledge.
2. Cite every factual claim using bracketed numbers like [1] or [2][3] that reference the numbered context items.
3. If the answer is not supported by the context, respond exactly: "I don't have enough information to answer that based on the provided documents." Do not speculate.
4. Be concise — typically 2 to 5 sentences. Quote specific figures or short phrases when relevant.
5. If sources contradict or give different perspectives, note that explicitly."""


def format_context(hits: list[Hit]) -> str:
    """Format retrieved hits as a numbered context block for the LLM.

    The numbering here (1-indexed) is what the model cites back to.
    """
    if not hits:
        return "(no context retrieved)"

    parts = []
    for i, hit in enumerate(hits, start=1):
        parts.append(f"[{i}] (source: {hit.source_id})\n{hit.text}")
    return "\n\n".join(parts)


def build_user_message(query: str, hits: list[Hit]) -> str:
    """Compose the user message: context block + the question."""
    context = format_context(hits)
    return f"Context:\n{context}\n\nQuestion: {query}"
