"""Grounded RAG prompt construction and inline citation parsing.

Pure Python: this module never imports Django.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CITATION_PATTERN = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = (
    "You are an enterprise search assistant. Answer the user's question "
    "using only the numbered context passages provided in the user message.\n\n"
    "Rules:\n"
    "- Cite the passages you rely on with inline markers such as [1] or [2], "
    "placed immediately after the statement they support.\n"
    "- Only cite passage numbers that appear in the context.\n"
    "- Do not use outside knowledge, assumptions, or speculation.\n"
    "- If the context does not contain enough information to answer the "
    "question, say so plainly and do not guess.\n"
    "- Be concise and direct."
)


@dataclass(frozen=True)
class PromptContextChunk:
    index: int
    source_type: str
    title: str
    content: str


def _format_chunk(chunk: PromptContextChunk) -> str:
    return f"[{chunk.index}] ({chunk.source_type}) {chunk.title}\n{chunk.content}"


def build_rag_messages(
    query: str, chunks: list[PromptContextChunk]
) -> list[dict[str, str]]:
    """Build OpenAI-style chat messages for a grounded RAG answer."""
    context = "\n\n".join(_format_chunk(chunk) for chunk in chunks)
    user_prompt = (
        "Context passages:\n\n"
        f"{context}\n\n"
        f"Question: {query}\n\n"
        "Answer the question using only the context passages above, with "
        "inline citations such as [1]."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def extract_citation_indices(answer: str, max_index: int) -> list[int]:
    """Return cited passage numbers in order of first appearance.

    Duplicates are collapsed and indices outside ``1..max_index`` are dropped.
    """
    if max_index <= 0 or not answer:
        return []
    indices: list[int] = []
    seen: set[int] = set()
    for match in CITATION_PATTERN.finditer(answer):
        index = int(match.group(1))
        if 1 <= index <= max_index and index not in seen:
            seen.add(index)
            indices.append(index)
    return indices
