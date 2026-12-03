"""Embedding providers used by the ingestion pipeline.

The OpenAI provider talks to any OpenAI-compatible embeddings endpoint
(OpenAI direct, AvalAI, or another gateway) via the official SDK.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from django.conf import settings
from openai import OpenAI


class BaseEmbeddingProvider(ABC):
    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text, in input order."""

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_texts([text])
        if not vectors:
            raise ValueError("Embedding provider returned no vectors")
        return vectors[0]


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        batch_size: int = 100,
        client: Any | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model = model or settings.OPENAI_EMBEDDING_MODEL
        self.batch_size = batch_size
        self.dimensions = settings.EMBEDDING_DIMENSIONS
        self.client = client or OpenAI(
            api_key=api_key or settings.OPENAI_API_KEY,
            base_url=base_url or settings.OPENAI_BASE_URL or None,
            timeout=60.0,
            # The SDK retries connection errors, timeouts, 408/409/429 and 5xx
            # responses with exponential backoff before surfacing the failure.
            max_retries=5,
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                encoding_format="float",
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            batch_vectors = [list(item.embedding) for item in ordered]
            for vector in batch_vectors:
                if len(vector) != self.dimensions:
                    raise ValueError(
                        f"Expected {self.dimensions}-dim embeddings from "
                        f"{self.model!r}, got {len(vector)}"
                    )
            vectors.extend(batch_vectors)
        return vectors


def get_embedding_provider() -> BaseEmbeddingProvider:
    """Factory used by tasks and tests; swap this to change providers."""
    return OpenAIEmbeddingProvider()
