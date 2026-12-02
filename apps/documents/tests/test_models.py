import pytest
from django.conf import settings
from django.contrib.postgres.search import SearchVector
from django.db import IntegrityError, connection, transaction
from pgvector.django import CosineDistance

from apps.documents.models import Document, DocumentChunk

pytestmark = pytest.mark.django_db


def make_document(**overrides):
    fields = {
        "source_type": Document.SourceType.SLACK,
        "external_id": "slack/eng/1710641123.json",
        "title": "Metrics ontology sync",
        "content": "Proposing canonical metric names and cardinality rules.",
    }
    fields.update(overrides)
    return Document.objects.create(**fields)


def test_vector_extension_installed():
    with connection.cursor() as cursor:
        cursor.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
        assert cursor.fetchone() is not None


def test_hnsw_index_exists():
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT indexdef FROM pg_indexes "
            "WHERE tablename = %s AND indexname = %s",
            ["documents_documentchunk", "chunk_embedding_hnsw"],
        )
        row = cursor.fetchone()
    assert row is not None
    assert "hnsw" in row[0].lower()


def test_search_vector_gin_index_exists():
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT indexdef FROM pg_indexes "
            "WHERE tablename = %s AND indexname = %s",
            ["documents_documentchunk", "chunk_search_vector_gin"],
        )
        row = cursor.fetchone()
    assert row is not None
    assert "gin" in row[0].lower()


def test_search_vector_can_be_populated():
    document = make_document()
    chunk = DocumentChunk.objects.create(
        document=document,
        chunk_index=0,
        content="rate limiter quota webhook",
    )

    DocumentChunk.objects.filter(pk=chunk.pk).update(
        search_vector=SearchVector("content")
    )

    chunk.refresh_from_db()
    assert chunk.search_vector is not None


def test_document_ingestion_status_defaults_to_pending():
    document = make_document()
    assert document.ingestion_status == Document.IngestionStatus.PENDING
    assert document.error_message == ""


def test_document_str_uses_title_then_external_id():
    document = make_document()
    assert str(document) == "Metrics ontology sync"

    untitled = make_document(
        external_id="slack/eng/1751234567.json",
        title="",
    )
    assert str(untitled) == "slack/eng/1751234567.json"


def test_document_source_type_and_external_id_are_unique():
    make_document()
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            make_document()


def test_same_external_id_allowed_across_source_types():
    make_document(source_type=Document.SourceType.SLACK, external_id="shared-1")
    document = make_document(source_type=Document.SourceType.JIRA, external_id="shared-1")
    assert document.pk is not None


def test_chunk_index_is_unique_per_document():
    document = make_document()
    DocumentChunk.objects.create(document=document, chunk_index=0, content="first")

    with pytest.raises(IntegrityError):
        with transaction.atomic():
            DocumentChunk.objects.create(document=document, chunk_index=0, content="duplicate")

    other_document = make_document(external_id="slack/eng/2.json")
    chunk = DocumentChunk.objects.create(document=other_document, chunk_index=0, content="fine")
    assert chunk.pk is not None


def test_chunk_embedding_roundtrip():
    document = make_document()
    vector = [0.5] * settings.EMBEDDING_DIMENSIONS
    chunk = DocumentChunk.objects.create(
        document=document,
        chunk_index=0,
        content="chunk text",
        token_count=42,
        embedding=vector,
    )

    chunk.refresh_from_db()
    assert len(chunk.embedding) == settings.EMBEDDING_DIMENSIONS
    assert chunk.embedding[0] == pytest.approx(0.5, abs=1e-6)
    assert chunk.token_count == 42


def test_cosine_distance_ordering():
    document = make_document()
    dimensions = settings.EMBEDDING_DIMENSIONS
    near = DocumentChunk.objects.create(
        document=document, chunk_index=0, content="near", embedding=[1.0] * dimensions
    )
    DocumentChunk.objects.create(
        document=document, chunk_index=1, content="far", embedding=[-1.0] * dimensions
    )

    ordered = list(
        DocumentChunk.objects.order_by(CosineDistance("embedding", [1.0] * dimensions))
    )
    assert ordered[0].pk == near.pk


def test_deleting_document_cascades_to_chunks():
    document = make_document()
    DocumentChunk.objects.create(document=document, chunk_index=0, content="chunk")
    document.delete()
    assert DocumentChunk.objects.count() == 0
