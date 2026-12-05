"""DeepSeek chat completion client.

Pure Python: this module never imports Django. Callers may pass configuration
explicitly (``apps.search.services`` wires Django settings in), and the
``get_llm_provider`` factory falls back to environment variables so the module
stays usable outside Django.

DeepSeek exposes an OpenAI-compatible API, so the official ``openai`` SDK is
used as the transport. Provider/network/timeout failures are wrapped into
typed exceptions so callers do not depend on SDK internals.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    OpenAIError,
)

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TIMEOUT_SECONDS = 30.0


class _UnlimitedMaxTokens:
    """Sentinel type: omit ``max_tokens`` from the API request entirely."""

    __slots__ = ()


UNLIMITED_MAX_TOKENS = _UnlimitedMaxTokens()


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


class LLMError(Exception):
    """Base class for LLM provider failures."""


class LLMTimeoutError(LLMError):
    """The LLM endpoint did not respond within the configured timeout."""


class LLMProviderError(LLMError):
    """The LLM endpoint could not be reached or returned an error."""


class BaseLLMProvider(ABC):
    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | _UnlimitedMaxTokens | None = None,
    ) -> LLMResponse:
        """Generate a completion for ``messages`` and report usage/latency.

        Pass :data:`UNLIMITED_MAX_TOKENS` to omit the ``max_tokens`` field and
        let the provider apply its own default. ``None`` keeps the provider's
        configured default.
        """


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


class DeepSeekLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        client: Any | None = None,
    ) -> None:
        self.api_key = (
            api_key
            if api_key is not None
            else os.environ.get("DEEPSEEK_API_KEY", "")
        )
        self.base_url = base_url or os.environ.get(
            "DEEPSEEK_BASE_URL", DEFAULT_BASE_URL
        )
        self.model = model or os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)
        self.temperature = (
            temperature
            if temperature is not None
            else _env_float("LLM_TEMPERATURE", DEFAULT_TEMPERATURE)
        )
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else _env_int("LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS)
        )
        self.timeout = (
            timeout
            if timeout is not None
            else _env_float("LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
        )
        if client is not None:
            self.client = client
        elif not self.api_key:
            raise LLMProviderError("DEEPSEEK_API_KEY is not configured")
        else:
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | _UnlimitedMaxTokens | None = None,
    ) -> LLMResponse:
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": (
                self.temperature if temperature is None else temperature
            ),
        }
        if max_tokens is not UNLIMITED_MAX_TOKENS:
            request_kwargs["max_tokens"] = (
                self.max_tokens if max_tokens is None else max_tokens
            )
        start = time.perf_counter()
        try:
            completion = self.client.chat.completions.create(**request_kwargs)
        except APITimeoutError as exc:
            raise LLMTimeoutError(
                f"LLM request timed out after {self.timeout:g}s"
            ) from exc
        except APIConnectionError as exc:
            raise LLMProviderError(
                f"LLM provider could not be reached: {exc}"
            ) from exc
        except APIStatusError as exc:
            raise LLMProviderError(
                f"LLM provider returned HTTP {exc.status_code}: {exc}"
            ) from exc
        except OpenAIError as exc:
            raise LLMProviderError(f"LLM request failed: {exc}") from exc
        except Exception as exc:
            raise LLMProviderError(f"LLM request failed: {exc}") from exc
        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)

        try:
            choice = completion.choices[0]
            content = choice.message.content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMProviderError(
                "LLM provider returned a malformed response"
            ) from exc

        usage = getattr(completion, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)

        return LLMResponse(
            content=content,
            model=getattr(completion, "model", None) or self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )


def get_llm_provider(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
) -> BaseLLMProvider:
    """Factory used by services and tests; swap this to change providers."""
    return DeepSeekLLMProvider(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
