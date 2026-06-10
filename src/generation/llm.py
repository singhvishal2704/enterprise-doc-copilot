"""LLM client wrapper for Groq.

Wraps the Groq SDK to expose a simple `generate(query, hits) -> Answer`
interface. Parses citation indices out of the model's response so
downstream code can render "cited" vs "considered but unused" sources.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from groq import Groq

from src.config import (
    GROQ_API_KEY,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
)
from src.generation.prompts import SYSTEM_PROMPT, build_user_message
from src.retrieval.vectorstore import Hit


@dataclass
class Answer:
    """A generated answer with its source attribution."""
    text: str
    sources: list[Hit]           # all retrieved chunks, in the order shown to the LLM
    cited_indices: list[int]     # 1-based indices the model actually cited
    model: str


# Matches [1], [42], [007] etc. — single bracketed integer.
_CITATION_RE = re.compile(r"\[(\d+)\]")


def _extract_cited_indices(text: str, n_sources: int) -> list[int]:
    """Find all [N] citations in `text`. Returns deduplicated, sorted, 1-based.

    Indices outside [1, n_sources] are dropped (model hallucinated a number).
    """
    seen: set[int] = set()
    for match in _CITATION_RE.findall(text):
        try:
            n = int(match)
        except ValueError:
            continue
        if 1 <= n <= n_sources:
            seen.add(n)
    return sorted(seen)


class LLMClient:
    """Thin wrapper around Groq's chat completion API."""

    def __init__(
        self,
        api_key: str | None = GROQ_API_KEY,
        model: str = LLM_MODEL,
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS,
    ):
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to your .env file "
                "(get a free key at https://console.groq.com)."
            )
        self._client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, query: str, hits: list[Hit]) -> Answer:
        """Generate a cited answer to `query` based on retrieved `hits`."""
        user_message = build_user_message(query, hits)

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        text = response.choices[0].message.content or ""
        cited = _extract_cited_indices(text, n_sources=len(hits))
        return Answer(text=text, sources=hits, cited_indices=cited, model=self.model)
