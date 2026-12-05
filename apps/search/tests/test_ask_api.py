import pytest
from django.conf import settings
from django.urls import reverse

from apps.search.models import SearchLog
from apps.search.services import NO_CONTEXT_ANSWER
from apps.search.tests.conftest import FakeReranker, vector
from core_ai.llm import LLMProviderError, LLMResponse, LLMTimeoutError
from core_ai.reranker import RerankResult

pytestmark = pytest.mark.django_db


class FakeLLMProvider:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate(self, messages, temperature=None, max_tokens=None):
        self.calls.append(list(messages))
        if self.error is not None:
            raise self.error
        return self.response


def make_llm_response(
    content="Payment timeouts are fixed by increasing the retry limit [1].",
):
    return LLMResponse(
        content=content,
        model="deepseek-flash",
        prompt_tokens=120,
        completion_tokens=18,
        total_tokens=138,
        latency_ms=15.0,
    )


@pytest.fixture
def install_llm(monkeypatch):
    def install(response=None, error=None):
        provider = FakeLLMProvider(response or make_llm_response(), error)
        monkeypatch.setattr(
            "apps.search.services._default_llm_provider", lambda: provider
        )
        return provider

    return install


@pytest.fixture
def seeded(document_factory, chunk_factory):
    document = document_factory(content="payments", title="Payments runbook")
    chunk = chunk_factory(
        document,
        content=(
            "Payment gateway timeouts are resolved by increasing the "
            "Stripe webhook retry limit"
        ),
        embedding=vector(1.0),
    )
    return document, chunk


@pytest.fixture
def default_reranker(monkeypatch):
    reranker = FakeReranker(
        [RerankResult(index=0, relevance_score=0.99)]
    )
    monkeypatch.setattr(
        "apps.search.services._default_reranker", lambda: reranker
    )
    return reranker


@pytest.fixture
def forbid_external_calls(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("invalid requests must not call external providers")

    monkeypatch.setattr("apps.search.services.get_embedding_provider", boom)
    monkeypatch.setattr("apps.search.services._default_reranker", boom)
    monkeypatch.setattr("apps.search.services._default_llm_provider", boom)


def post_ask(client, payload):
    return client.post(
        reverse("search:ask"), data=payload, content_type="application/json"
    )


def test_ask_returns_grounded_answer_with_citations(
    client,
    seeded,
    install_embedding_provider,
    default_reranker,
    install_llm,
):
    document, chunk = seeded
    install_embedding_provider(vector(1.0))
    provider = install_llm()

    response = post_ask(client, {"query": "payment timeout"})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "payment timeout"
    assert (
        body["answer"]
        == "Payment timeouts are fixed by increasing the retry limit [1]."
    )
    assert body["strategy"] == "hybrid_rerank"
    assert body["model"] == "deepseek-flash"
    assert body["fallback_used"] is False
    assert body["citations"] == [
        {
            "citation_index": 1,
            "chunk_id": chunk.pk,
            "document_id": document.pk,
            "external_id": document.external_id,
            "source_type": "slack",
            "title": "Payments runbook",
            "score": pytest.approx(0.99),
        }
    ]
    assert body["sources"] == [
        {
            "chunk_id": chunk.pk,
            "document_id": document.pk,
            "external_id": document.external_id,
            "source_type": "slack",
            "title": "Payments runbook",
            "content": chunk.content,
            "score": pytest.approx(0.99),
            "rank": 1,
        }
    ]
    assert body["usage"] == {
        "prompt_tokens": 120,
        "completion_tokens": 18,
        "total_tokens": 138,
    }
    assert set(body["latency_ms"]) == {"retrieval", "llm", "total"}
    assert isinstance(body["latency_ms"]["retrieval"], int)
    assert body["latency_ms"]["llm"] == 15
    assert isinstance(body["latency_ms"]["total"], int)

    assert len(provider.calls) == 1
    messages = provider.calls[0]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "Question: payment timeout" in messages[1]["content"]
    assert chunk.content in messages[1]["content"]

    log = SearchLog.objects.get()
    assert log.status == SearchLog.Status.SUCCESS
    assert log.retrieved_chunk_ids == [chunk.pk]


def test_ask_with_no_retrieval_returns_grounded_message_without_llm(
    client, install_embedding_provider, install_llm
):
    install_embedding_provider(vector(1.0))
    provider = install_llm()

    response = post_ask(client, {"query": "nothing in the corpus"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == NO_CONTEXT_ANSWER
    assert body["model"] == settings.DEEPSEEK_MODEL
    assert body["citations"] == []
    assert body["sources"] == []
    assert body["usage"] == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    assert body["latency_ms"]["llm"] == 0
    assert body["latency_ms"]["total"] >= 0
    assert provider.calls == []


def test_llm_timeout_returns_503(
    client,
    seeded,
    install_embedding_provider,
    default_reranker,
    install_llm,
):
    install_embedding_provider(vector(1.0))
    install_llm(error=LLMTimeoutError("LLM request timed out after 30s"))

    response = post_ask(client, {"query": "payment timeout"})

    assert response.status_code == 503
    assert "timed out" in response.json()["detail"]


def test_llm_provider_error_returns_502(
    client,
    seeded,
    install_embedding_provider,
    default_reranker,
    install_llm,
):
    install_embedding_provider(vector(1.0))
    install_llm(error=LLMProviderError("LLM provider returned HTTP 503: busy"))

    response = post_ask(client, {"query": "payment timeout"})

    assert response.status_code == 502
    assert response.json()["detail"] == "LLM provider returned HTTP 503: busy"


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({}, "query"),
        ({"query": ""}, "query"),
        ({"query": "   "}, "query"),
        ({"query": "x" * 1001}, "query"),
        ({"query": "ok", "strategy": "bm25"}, "strategy"),
        ({"query": "ok", "top_k": 0}, "top_k"),
        ({"query": "ok", "top_k": 21}, "top_k"),
        ({"query": "ok", "top_k": "many"}, "top_k"),
        ({"query": "ok", "source_types": ["pigeon_carrier"]}, "source_types"),
        ({"query": "ok", "source_types": "slack"}, "source_types"),
    ],
)
def test_invalid_requests_return_400_without_external_calls(
    client, forbid_external_calls, payload, field
):
    response = post_ask(client, payload)

    assert response.status_code == 400
    assert field in response.json()
    assert SearchLog.objects.count() == 0
