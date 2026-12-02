import pytest

from apps.search.models import SearchLog

pytestmark = pytest.mark.django_db


def test_search_log_records_strategy_and_retrieved_chunks():
    log = SearchLog.objects.create(
        query="SLA carve-out for customer-managed VPC",
        strategy="hybrid_rerank",
        results_count=3,
        latency_ms=120,
        retrieved_chunk_ids=[1, 2, 3],
    )

    log.refresh_from_db()
    assert log.strategy == "hybrid_rerank"
    assert log.retrieved_chunk_ids == [1, 2, 3]
    assert log.status == SearchLog.Status.SUCCESS


def test_retrieved_chunk_ids_default_to_empty_list():
    log = SearchLog.objects.create(query="metrics ontology", strategy="vector")
    assert log.retrieved_chunk_ids == []
