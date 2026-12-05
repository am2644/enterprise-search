import pytest
from django.conf import settings

from apps.search import services
from apps.search.services import (
    NO_CONTEXT_ANSWER,
    AskResult,
    RetrievedChunk,
    RetrievalResult,
    answer_question,
)
from core_ai.llm import LLMProviderError, LLMResponse


class FakeLLMProvider:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate(self, messages, temperature=None, max_tokens=None):
        self.calls.append(
            {
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.error is not None:
            raise self.error
        return self.response


def make_hits():
    return [
        RetrievedChunk(
            chunk_id=101,
            document_id=11,
            external_id="slack-1",
            source_type="slack",
            title="Payments runbook",
            content="Retry limit is 5.",
            score=0.91,
            rank=1,
        ),
        RetrievedChunk(
            chunk_id=202,
            document_id=22,
            external_id="conf-2",
            source_type="confluence",
            title="Stripe guide",
            content="Webhooks use exponential backoff.",
            score=0.72,
            rank=2,
        ),
    ]


def install_search(
    monkeypatch, *, results=None, latency_ms=12, fallback_used=False
):
    calls = []

    def fake_search(**kwargs):
        calls.append(kwargs)
        return RetrievalResult(
            query=kwargs["query"].strip(),
            strategy=kwargs["strategy"],
            results=[] if results is None else results,
            latency_ms=latency_ms,
            fallback_used=fallback_used,
        )

    monkeypatch.setattr(services, "search", fake_search)
    return calls


def make_llm_response(content="Fix it by raising the limit [1]."):
    return LLMResponse(
        content=content,
        model="deepseek-flash",
        prompt_tokens=300,
        completion_tokens=42,
        total_tokens=342,
        latency_ms=850.4,
    )


def test_answer_question_runs_retrieval_then_llm(monkeypatch):
    hits = make_hits()
    search_calls = install_search(monkeypatch, results=hits)
    provider = FakeLLMProvider(
        response=make_llm_response(
            "Raise the limit [1]. See the runbook [2]; again [1] and [9]."
        )
    )

    result = answer_question(
        "payment timeout",
        strategy="hybrid",
        top_k=2,
        source_types=["slack", "confluence"],
        llm_provider=provider,
    )

    assert isinstance(result, AskResult)
    assert search_calls == [
        {
            "query": "payment timeout",
            "strategy": "hybrid",
            "top_k": 2,
            "source_types": ["slack", "confluence"],
            "embedding_provider": None,
            "reranker": None,
        }
    ]
    assert len(provider.calls) == 1
    messages = provider.calls[0]["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    user_prompt = messages[1]["content"]
    assert "[1] (slack) Payments runbook\nRetry limit is 5." in user_prompt
    assert (
        "[2] (confluence) Stripe guide\n"
        "Webhooks use exponential backoff."
    ) in user_prompt
    assert "Question: payment timeout" in user_prompt

    assert result.answer == "Raise the limit [1]. See the runbook [2]; again [1] and [9]."
    assert result.strategy == "hybrid"
    assert result.model == "deepseek-flash"
    assert result.fallback_used is False
    assert result.sources == hits
    assert result.citations == [
        services.Citation(
            citation_index=1,
            chunk_id=101,
            document_id=11,
            external_id="slack-1",
            source_type="slack",
            title="Payments runbook",
            score=0.91,
        ),
        services.Citation(
            citation_index=2,
            chunk_id=202,
            document_id=22,
            external_id="conf-2",
            source_type="confluence",
            title="Stripe guide",
            score=0.72,
        ),
    ]
    assert (result.prompt_tokens, result.completion_tokens) == (300, 42)
    assert result.total_tokens == 342
    assert result.retrieval_latency_ms == 12
    assert result.llm_latency_ms == 850
    assert isinstance(result.total_latency_ms, int)
    assert result.total_latency_ms >= 0


def test_answer_question_without_citations_returns_empty_list(monkeypatch):
    install_search(monkeypatch, results=make_hits())
    provider = FakeLLMProvider(
        response=make_llm_response("The context does not answer this.")
    )

    result = answer_question("unrelated", llm_provider=provider)

    assert result.citations == []
    assert len(result.sources) == 2


def test_zero_context_skips_llm_and_returns_grounded_message(monkeypatch):
    install_search(monkeypatch, results=[], latency_ms=9, fallback_used=True)
    provider = FakeLLMProvider()

    result = answer_question("nothing matches", llm_provider=provider)

    assert provider.calls == []
    assert result.answer == NO_CONTEXT_ANSWER
    assert result.model == settings.DEEPSEEK_MODEL
    assert result.citations == []
    assert result.sources == []
    assert result.fallback_used is True
    assert (
        result.prompt_tokens,
        result.completion_tokens,
        result.total_tokens,
    ) == (0, 0, 0)
    assert result.retrieval_latency_ms == 9
    assert result.llm_latency_ms == 0
    assert isinstance(result.total_latency_ms, int)
    assert result.total_latency_ms >= 0


def test_uses_default_provider_when_not_injected(monkeypatch):
    install_search(monkeypatch, results=make_hits())
    provider = FakeLLMProvider(response=make_llm_response("Answer [1]."))
    monkeypatch.setattr(
        services, "_default_llm_provider", lambda: provider
    )

    result = answer_question("payment timeout")

    assert len(provider.calls) == 1
    assert result.answer == "Answer [1]."


def test_llm_errors_propagate_from_the_service(monkeypatch):
    install_search(monkeypatch, results=make_hits())
    provider = FakeLLMProvider(error=LLMProviderError("upstream down"))

    with pytest.raises(LLMProviderError, match="upstream down"):
        answer_question("payment timeout", llm_provider=provider)
