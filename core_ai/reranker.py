"""Cohere-compatible reranking client.

Pure Python: this module never imports Django. Callers pass configuration
explicitly (``apps.search.services`` wires Django settings in); the
``get_reranker`` factory falls back to environment variables so the module
stays usable outside Django.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

DEFAULT_BASE_URL = "https://api.avalai.ir/v1"
DEFAULT_MODEL = "cohere-rerank-v4.0-fast"
DEFAULT_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class RerankResult:
    index: int
    relevance_score: float


class RerankerError(Exception):
    """Base class for reranker failures."""


class RerankerTimeoutError(RerankerError):
    """The rerank endpoint did not respond within the timeout."""


class RerankerNetworkError(RerankerError):
    """The rerank endpoint could not be reached."""


class RerankerResponseError(RerankerError):
    """The rerank endpoint returned a malformed response."""


class RerankerHTTPError(RerankerError):
    """The rerank endpoint returned a non-2xx HTTP status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def is_server_error(self) -> bool:
        return self.status_code >= 500


class BaseReranker(ABC):
    @abstractmethod
    def rerank(
        self, query: str, documents: list[str], top_n: int
    ) -> list[RerankResult]:
        """Score ``documents`` against ``query`` and return the best ``top_n``."""


class AvalAIReranker(BaseReranker):
    """Client for an AvalAI-hosted Cohere-compatible ``/rerank`` endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        base = base_url.rstrip("/")
        self.endpoint = base if base.endswith("/rerank") else f"{base}/rerank"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def rerank(
        self, query: str, documents: list[str], top_n: int
    ) -> list[RerankResult]:
        if not documents or top_n <= 0:
            return []
        top_n = min(top_n, len(documents))
        payload = {
            "model": self.model,
            "query": query,
            "documents": list(documents),
            "top_n": top_n,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(self.endpoint, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise RerankerTimeoutError(
                f"Rerank request timed out after {self.timeout}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise RerankerNetworkError(f"Rerank request failed: {exc}") from exc

        if response.status_code >= 400:
            raise RerankerHTTPError(
                response.status_code,
                f"Rerank API returned HTTP {response.status_code}: "
                f"{response.text[:500]}",
            )

        try:
            data = response.json()
            # The API does not echo document text back; ``index`` refers to the
            # position in the submitted ``documents`` list.
            results = [
                RerankResult(
                    index=int(item["index"]),
                    relevance_score=float(item["relevance_score"]),
                )
                for item in data["results"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise RerankerResponseError(
                "Rerank API returned a malformed response"
            ) from exc

        valid = [item for item in results if 0 <= item.index < len(documents)]
        valid.sort(key=lambda item: (-item.relevance_score, item.index))
        return valid[:top_n]


def get_reranker(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
) -> AvalAIReranker:
    """Factory for dependency injection; defaults come from the environment."""
    return AvalAIReranker(
        api_key=api_key
        or os.environ.get("RERANK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("AVALAI_API_KEY", ""),
        base_url=base_url or os.environ.get("RERANK_BASE_URL", DEFAULT_BASE_URL),
        model=model or os.environ.get("RERANK_MODEL", DEFAULT_MODEL),
        timeout=float(
            timeout
            if timeout is not None
            else os.environ.get("RERANK_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
        ),
    )
