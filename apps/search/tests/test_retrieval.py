import pytest
from django.conf import settings

from apps.documents.models import Document
from apps.search.models import SearchLog
from apps.search.services import search
from apps.search.tests.conftest import FakeReranker, vector
from core_ai.reranker import (
    RerankResult,
    RerankerHTTPError,
    RerankerNetworkError,
    RerankerTimeoutError,
)

pytestmark = pytest.mark.django_db


class ExplodingEmbeddingProvider:
    def embed_query(self, text):
        raise RuntimeError("embedding provider down")


def seed_two_documents(document_factory, chunk_factory):
    """Vector order: near, far. Keyword order: none (query has no terms)."""
    near_doc = document_factory(content="near document")
    far_doc = document_factory(
        source_type=Document.SourceType.GMAIL, content="far document"
    )
    near = chunk_factory(near_doc, content="near chunk", embedding=vector(1.0))
    far = chunk_factory(far_doc, content="far chunk", embedding=vector(0.0, 1.0))
    return near_doc, near, far_doc, far


def seed_hybrid_corpus(document_factory, chunk_factory):
    """Three chunks whose vector/keyword rankings differ.

    Vector (query=e0): vector_doc, both_doc, keyword_doc
    Keyword ("zebra"): keyword_doc (3 hits), both_doc (2 hits)
    """
    vector_doc = document_factory(content="alpha only")
    both_doc = document_factory(content="zebra twice")
    keyword_doc = document_factory(content="zebra thrice")
    vector_hit = chunk_factory(
        vector_doc, content="alpha alpha", embedding=vector(1.0)
    )
    both_hit = chunk_factory(
        both_doc, content="zebra zebra", embedding=vector(0.8, 0.6)
    )
    keyword_hit = chunk_factory(
        keyword_doc, content="zebra zebra zebra", embedding=vector(0.0, 1.0)
    )
    return vector_hit, both_hit, keyword_hit


def test_vector_search_orders_by_cosine_similarity(
    document_factory, chunk_factory, install_embedding_provider
):
    near_doc, near, far_doc, far = seed_two_documents(
        document_factory, chunk_factory
    )
    provider = install_embedding_provider(vector(1.0))

    result = search(query="anything", strategy="vector", top_k=5)

    assert [hit.chunk_id for hit in result.results] == [near.pk, far.pk]
    assert [hit.rank for hit in result.results] == [1, 2]
    assert result.results[0].score == pytest.approx(1.0, abs=1e-6)
    assert result.results[1].score == pytest.approx(0.0, abs=1e-6)
    hit = result.results[0]
    assert hit.document_id == near_doc.pk
    assert hit.external_id == near_doc.external_id
    assert hit.source_type == near_doc.source_type
    assert hit.title == near_doc.title
    assert hit.content == near.content
    assert provider.queries == ["anything"]
    assert result.fallback_used is False


def test_keyword_search_returns_only_matching_chunks(document_factory, chunk_factory):
    payment_doc = document_factory(content="payments")
    coffee_doc = document_factory(content="coffee")
    payment = chunk_factory(
        payment_doc,
        content="Payment gateway timeouts are resolved by raising the Stripe retry limit",
    )
    chunk_factory(coffee_doc, content="The office coffee machine is broken")

    result = search(query="payment gateway timeout", strategy="keyword", top_k=5)

    assert [hit.chunk_id for hit in result.results] == [payment.pk]
    assert result.results[0].score > 0
    assert result.results[0].rank == 1


def test_keyword_search_orders_by_rank_score(document_factory, chunk_factory):
    strong_doc = document_factory(content="strong")
    weak_doc = document_factory(content="weak")
    strong = chunk_factory(strong_doc, content="zebra zebra zebra")
    weak = chunk_factory(weak_doc, content="zebra")

    result = search(query="zebra", strategy="keyword", top_k=5)

    assert [hit.chunk_id for hit in result.results] == [strong.pk, weak.pk]
    assert result.results[0].score > result.results[1].score


@pytest.mark.parametrize(
    "strategy", ["vector", "keyword", "hybrid", "hybrid_rerank"]
)
def test_search_excludes_documents_that_are_not_completed(
    strategy, document_factory, chunk_factory, install_embedding_provider
):
    completed_doc = document_factory(content="completed")
    failed_doc = document_factory(
        content="failed", status=Document.IngestionStatus.FAILED
    )
    completed = chunk_factory(
        completed_doc, content="payment retry stripe", embedding=vector(1.0)
    )
    chunk_factory(failed_doc, content="payment retry stripe", embedding=vector(1.0))
    install_embedding_provider(vector(1.0))

    kwargs = {}
    if strategy == "hybrid_rerank":
        kwargs["reranker"] = FakeReranker([RerankResult(0, 0.9)])
    result = search(query="payment retry stripe", strategy=strategy, top_k=5, **kwargs)

    assert [hit.chunk_id for hit in result.results] == [completed.pk]


@pytest.mark.parametrize(
    "strategy", ["vector", "keyword", "hybrid", "hybrid_rerank"]
)
def test_source_type_filter_restricts_every_strategy(
    strategy, document_factory, chunk_factory, install_embedding_provider
):
    slack_doc = document_factory(
        source_type=Document.SourceType.SLACK, content="budget"
    )
    gmail_doc = document_factory(
        source_type=Document.SourceType.GMAIL, content="budget"
    )
    slack_chunk = chunk_factory(
        slack_doc, content="budget planning zebra", embedding=vector(1.0)
    )
    chunk_factory(gmail_doc, content="budget planning zebra", embedding=vector(1.0))
    install_embedding_provider(vector(1.0))

    kwargs = {}
    if strategy == "hybrid_rerank":
        kwargs["reranker"] = FakeReranker([RerankResult(0, 0.9)])
    result = search(
        query="budget planning zebra",
        strategy=strategy,
        top_k=10,
        source_types=[Document.SourceType.SLACK],
        **kwargs,
    )

    assert [hit.chunk_id for hit in result.results] == [slack_chunk.pk]
    log = SearchLog.objects.order_by("-id").first()
    assert log.filters == {"source_types": ["slack"]}


def test_hybrid_search_fuses_rankings_with_rrf(
    document_factory, chunk_factory, install_embedding_provider
):
    vector_hit, both_hit, keyword_hit = seed_hybrid_corpus(
        document_factory, chunk_factory
    )
    install_embedding_provider(vector(1.0))

    result = search(query="zebra", strategy="hybrid", top_k=3)

    k = settings.RRF_K
    assert [hit.chunk_id for hit in result.results] == [
        keyword_hit.pk,
        both_hit.pk,
        vector_hit.pk,
    ]
    assert result.results[0].score == pytest.approx(1 / (k + 1) + 1 / (k + 3))
    assert result.results[1].score == pytest.approx(1 / (k + 2) + 1 / (k + 2))
    assert result.results[2].score == pytest.approx(1 / (k + 1))
    assert [hit.rank for hit in result.results] == [1, 2, 3]


def test_hybrid_search_honors_top_k(
    document_factory, chunk_factory, install_embedding_provider
):
    seed_hybrid_corpus(document_factory, chunk_factory)
    install_embedding_provider(vector(1.0))

    result = search(query="zebra", strategy="hybrid", top_k=2)

    assert len(result.results) == 2
    log = SearchLog.objects.get()
    assert log.results_count == 2
    assert len(log.retrieved_chunk_ids) == 2


def test_hybrid_rerank_reorders_candidates_by_relevance(
    document_factory, chunk_factory, install_embedding_provider
):
    vector_hit, both_hit, keyword_hit = seed_hybrid_corpus(
        document_factory, chunk_factory
    )
    install_embedding_provider(vector(1.0))
    reranker = FakeReranker(
        [
            RerankResult(index=1, relevance_score=0.9),
            RerankResult(index=0, relevance_score=0.4),
        ]
    )

    result = search(
        query="zebra", strategy="hybrid_rerank", top_k=2, reranker=reranker
    )

    assert result.fallback_used is False
    # RRF candidate order is [keyword_hit, both_hit, vector_hit]; the fake
    # reranker swaps the first two by returning indices 1 and 0.
    assert [hit.chunk_id for hit in result.results] == [both_hit.pk, keyword_hit.pk]
    assert [hit.score for hit in result.results] == [0.9, 0.4]
    assert [hit.rank for hit in result.results] == [1, 2]
    call = reranker.calls[0]
    assert call["query"] == "zebra"
    assert call["top_n"] == 2
    assert call["documents"] == [keyword_hit.content, both_hit.content, vector_hit.content]
    log = SearchLog.objects.get()
    assert log.status == SearchLog.Status.SUCCESS
    assert log.strategy == "hybrid_rerank"
    assert log.retrieved_chunk_ids == [both_hit.pk, keyword_hit.pk]


@pytest.mark.parametrize(
    "error",
    [
        RerankerHTTPError(503, "service unavailable"),
        RerankerTimeoutError("timed out"),
        RerankerNetworkError("connection refused"),
    ],
)
def test_hybrid_rerank_degrades_to_rrf_order_on_reranker_failure(
    error, document_factory, chunk_factory, install_embedding_provider
):
    vector_hit, both_hit, keyword_hit = seed_hybrid_corpus(
        document_factory, chunk_factory
    )
    install_embedding_provider(vector(1.0))
    reranker = FakeReranker(error=error)

    result = search(
        query="zebra", strategy="hybrid_rerank", top_k=3, reranker=reranker
    )

    assert result.fallback_used is True
    assert [hit.chunk_id for hit in result.results] == [
        keyword_hit.pk,
        both_hit.pk,
        vector_hit.pk,
    ]
    assert [hit.rank for hit in result.results] == [1, 2, 3]
    log = SearchLog.objects.get()
    assert log.status == SearchLog.Status.DEGRADED
    assert log.results_count == 3


def test_hybrid_rerank_propagates_client_errors(
    document_factory, chunk_factory, install_embedding_provider
):
    seed_hybrid_corpus(document_factory, chunk_factory)
    install_embedding_provider(vector(1.0))
    reranker = FakeReranker(error=RerankerHTTPError(400, "model not found"))

    with pytest.raises(RerankerHTTPError):
        search(query="zebra", strategy="hybrid_rerank", top_k=2, reranker=reranker)

    log = SearchLog.objects.get()
    assert log.status == SearchLog.Status.ERROR
    assert log.results_count == 0
    assert log.retrieved_chunk_ids == []
    assert log.latency_ms is not None


def test_retrieval_errors_are_logged_then_raised(
    document_factory, chunk_factory
):
    seed_two_documents(document_factory, chunk_factory)
    provider = ExplodingEmbeddingProvider()

    with pytest.raises(RuntimeError, match="embedding provider down"):
        search(
            query="anything",
            strategy="vector",
            top_k=5,
            embedding_provider=provider,
        )

    log = SearchLog.objects.get()
    assert log.status == SearchLog.Status.ERROR
    assert log.query == "anything"
    assert log.strategy == "vector"
    assert log.results_count == 0
    assert log.retrieved_chunk_ids == []


def test_search_log_captures_request_metadata(
    document_factory, chunk_factory
):
    strong_doc = document_factory(
        source_type=Document.SourceType.SLACK, content="strong"
    )
    strong = chunk_factory(strong_doc, content="zebra zebra zebra")

    result = search(
        query="  zebra  ",
        strategy="keyword",
        top_k=5,
        source_types=["slack"],
    )

    log = SearchLog.objects.get()
    assert log.query == "zebra"
    assert log.strategy == "keyword"
    assert log.status == SearchLog.Status.SUCCESS
    assert log.results_count == 1
    assert log.latency_ms == result.latency_ms
    assert log.filters == {"source_types": ["slack"]}
    assert log.retrieved_chunk_ids == [strong.pk]


def test_empty_query_is_rejected_without_a_log():
    with pytest.raises(ValueError, match="query must not be empty"):
        search(query="   ", strategy="keyword", top_k=5)
    assert SearchLog.objects.count() == 0


def test_invalid_source_types_are_rejected():
    with pytest.raises(ValueError, match="Invalid source_types"):
        search(
            query="anything",
            strategy="keyword",
            top_k=5,
            source_types=["pigeon_carrier"],
        )
    assert SearchLog.objects.count() == 0
