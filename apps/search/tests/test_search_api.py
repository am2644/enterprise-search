import pytest
from django.urls import reverse

from apps.documents.models import Document
from apps.search.models import SearchLog
from apps.search.tests.conftest import FakeReranker, vector
from core_ai.reranker import RerankResult

pytestmark = pytest.mark.django_db


class ExplodingEmbeddingProvider:
    def embed_query(self, text):
        raise RuntimeError("upstream embedding failure")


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
    reranker = FakeReranker([RerankResult(index=0, relevance_score=0.99)])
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


def post_search(client, payload):
    return client.post(
        reverse("search:search"), data=payload, content_type="application/json"
    )


def test_search_returns_results_and_persists_log(
    client, seeded, install_embedding_provider, default_reranker
):
    document, chunk = seeded
    install_embedding_provider(vector(1.0))

    response = post_search(
        client, {"query": "payment gateway timeout"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "payment gateway timeout"
    assert body["strategy"] == "hybrid_rerank"
    assert body["fallback_used"] is False
    assert body["total_results"] == 1
    assert isinstance(body["latency_ms"], int)
    assert body["results"] == [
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

    log = SearchLog.objects.get()
    assert log.query == "payment gateway timeout"
    assert log.strategy == "hybrid_rerank"
    assert log.status == SearchLog.Status.SUCCESS
    assert log.results_count == 1
    assert log.latency_ms == body["latency_ms"]
    assert log.filters == {}
    assert log.retrieved_chunk_ids == [chunk.pk]


def test_search_filters_by_source_type_and_logs_filters(
    client, seeded, document_factory, chunk_factory, install_embedding_provider,
    default_reranker,
):
    document, chunk = seeded
    gmail_doc = document_factory(
        source_type=Document.SourceType.GMAIL, content="payment gateway timeout"
    )
    chunk_factory(
        gmail_doc,
        content="Payment gateway timeout troubleshooting for Gmail alerts",
        embedding=vector(1.0),
    )
    install_embedding_provider(vector(1.0))

    response = post_search(
        client,
        {
            "query": "payment gateway timeout",
            "source_types": ["slack"],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert [hit["chunk_id"] for hit in body["results"]] == [chunk.pk]
    log = SearchLog.objects.get()
    assert log.filters == {"source_types": ["slack"]}


def test_vector_strategy_returns_scores(client, seeded, install_embedding_provider):
    _, chunk = seeded
    install_embedding_provider(vector(1.0))

    response = post_search(
        client, {"query": "payment", "strategy": "vector", "top_k": 3}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "vector"
    assert body["results"][0]["chunk_id"] == chunk.pk
    assert body["results"][0]["score"] == pytest.approx(1.0, abs=1e-6)
    assert SearchLog.objects.get().strategy == "vector"


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({}, "query"),
        ({"query": ""}, "query"),
        ({"query": "   "}, "query"),
        ({"query": "x" * 1001}, "query"),
        ({"query": "ok", "strategy": "bm25"}, "strategy"),
        ({"query": "ok", "top_k": 0}, "top_k"),
        ({"query": "ok", "top_k": 51}, "top_k"),
        ({"query": "ok", "top_k": "many"}, "top_k"),
        ({"query": "ok", "source_types": ["pigeon_carrier"]}, "source_types"),
        ({"query": "ok", "source_types": "slack"}, "source_types"),
    ],
)
def test_invalid_requests_return_400_without_logging(
    client, forbid_external_calls, payload, field
):
    response = post_search(client, payload)

    assert response.status_code == 400
    assert field in response.json()
    assert SearchLog.objects.count() == 0


def test_unexpected_retrieval_errors_return_500_and_log_error(
    client, seeded, monkeypatch
):
    monkeypatch.setattr(
        "apps.search.services.get_embedding_provider",
        lambda: ExplodingEmbeddingProvider(),
    )
    client.raise_request_exception = False

    response = post_search(
        client, {"query": "payment", "strategy": "vector"}
    )

    assert response.status_code == 500
    log = SearchLog.objects.get()
    assert log.query == "payment"
    assert log.strategy == "vector"
    assert log.status == SearchLog.Status.ERROR
    assert log.results_count == 0
    assert log.retrieved_chunk_ids == []
