"""Token-aware text chunking strategies for the ingestion pipeline.

Framework-free by design: no Django imports, so the strategies stay reusable
outside the web stack and easy to exercise in Phase 5 evaluations.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import tiktoken

ENCODING_NAME = "cl100k_base"
RECURSIVE_SEPARATORS = ("\n\n", "\n", ". ", " ")
SUPPORTED_STRATEGIES = ("fixed", "recursive")


@dataclass(frozen=True)
class ChunkResult:
    chunk_index: int
    content: str
    token_count: int


@lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def _encode(encoding: tiktoken.Encoding, text: str) -> list[int]:
    # Corpus text can contain tokenizer special-token literals (e.g.
    # "<|endoftext|>"); encode them as ordinary text instead of raising.
    return encoding.encode(text, disallowed_special=())


def chunk_text(
    text: str,
    strategy: str = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    context_prefix: str = "",
) -> list[ChunkResult]:
    """Split ``text`` into token-bounded chunks.

    ``chunk_size`` is the token budget per chunk *including* ``context_prefix``
    (so every stored chunk fits the same embedding budget). ``chunk_overlap``
    is the number of body tokens shared between consecutive chunks.
    ``token_count`` always reflects the final content that will be embedded.
    """
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(
            f"Unknown strategy {strategy!r}; expected one of {SUPPORTED_STRATEGIES}"
        )
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = (text or "").strip()
    if not text:
        return []

    encoding = _encoding()
    prefix = context_prefix or ""
    prefix_tokens = len(_encode(encoding, prefix)) if prefix else 0
    body_budget = chunk_size - prefix_tokens
    if body_budget <= 0:
        raise ValueError("context_prefix consumes the entire chunk_size budget")

    if strategy == "fixed":
        spans = _fixed_spans(encoding, text, body_budget, chunk_overlap)
    else:
        spans = _recursive_spans(encoding, text, body_budget, chunk_overlap)

    chunks: list[ChunkResult] = []
    for span in spans:
        body = _decode_within_budget(encoding, span, body_budget)
        if not body:
            continue
        content = f"{prefix}{body}"
        chunks.append(
            ChunkResult(
                chunk_index=len(chunks),
                content=content,
                token_count=len(_encode(encoding, content)),
            )
        )
    return chunks


def _fixed_spans(
    encoding: tiktoken.Encoding,
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[list[int]]:
    tokens = _encode(encoding, text)
    if not tokens:
        return []
    step = chunk_size - chunk_overlap
    spans: list[list[int]] = []
    for start in range(0, len(tokens), step):
        spans.append(tokens[start : start + chunk_size])
        if start + chunk_size >= len(tokens):
            break
    return spans


def _recursive_spans(
    encoding: tiktoken.Encoding,
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[list[int]]:
    pieces = _split_pieces(encoding, text, chunk_size, RECURSIVE_SEPARATORS)
    spans: list[list[int]] = []
    current: list[int] = []
    for piece in pieces:
        piece_tokens = _encode(encoding, piece)
        if not piece_tokens:
            continue
        if current and len(current) + len(piece_tokens) > chunk_size:
            # Re-encode the decoded body so the overlap boundary is defined by
            # the text that is actually stored, not the pre-decode token slice.
            finalized = _encode(
                encoding, _decode_within_budget(encoding, current, chunk_size)
            )
            spans.append(finalized)
            if chunk_overlap:
                current = finalized[-chunk_overlap:]
                overflow = len(current) + len(piece_tokens) - chunk_size
                if overflow > 0:
                    current = current[overflow:]
            else:
                current = []
        current.extend(piece_tokens)
    if current:
        spans.append(current)
    return spans


def _split_pieces(
    encoding: tiktoken.Encoding,
    text: str,
    chunk_size: int,
    separators: tuple[str, ...],
) -> list[str]:
    """Recursively split ``text`` into pieces of at most ``chunk_size`` tokens."""
    if len(_encode(encoding, text)) <= chunk_size:
        return [text]
    if not separators:
        tokens = _encode(encoding, text)
        return [
            encoding.decode(tokens[i : i + chunk_size])
            for i in range(0, len(tokens), chunk_size)
        ]
    separator, remaining = separators[0], separators[1:]
    parts = _split_keeping_separator(text, separator)
    if len(parts) <= 1:
        return _split_pieces(encoding, text, chunk_size, remaining)
    pieces: list[str] = []
    for part in parts:
        if not part.strip():
            continue
        if len(_encode(encoding, part)) <= chunk_size:
            pieces.append(part)
        else:
            pieces.extend(_split_pieces(encoding, part, chunk_size, remaining))
    return pieces


def _split_keeping_separator(text: str, separator: str) -> list[str]:
    if separator not in text:
        return [text]
    parts = text.split(separator)
    return [part + separator for part in parts[:-1]] + [parts[-1]]


def _decode_within_budget(
    encoding: tiktoken.Encoding,
    tokens: list[int],
    budget: int,
) -> str:
    body = encoding.decode(tokens).strip()
    while body and len(_encode(encoding, body)) > budget:
        tokens = tokens[:-1]
        body = encoding.decode(tokens).strip()
    return body
