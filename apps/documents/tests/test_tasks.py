import pytest
from django.conf import settings

from apps.documents.models import Document, DocumentChunk
from apps.documents.tasks import ingest_document_task
from config.celery import app as celery_app

pytestmark = pytest.mark.django_db


@pytest.fixture
def eager_celery():
    previous = celery_app.conf.task_always_eager
    celery_app.conf.task_always_eager = True
    yield
    celery_app.conf.task_always_eager = previous

LONG_CONTENT = "\n\n".join(
    f"Paragraph {i} explains the retrieval pipeline in enough detail to produce "
    f"several chunks. It covers chunking, embeddings, and indexing."
    for i in range(12)
)


def make_document(**overrides):
    fields = {
        "source_type": Document.SourceType.SLACK,
        "external_id": "dsid_task_doc",
        "title": "Metrics thread",
        "content": LONG_CONTENT,
    }
    fields.update(overrides)
    return Document.objects.create(**fields)


def test_ingestion_completes_and_populates_chunks(fake_embedding_provider):
    document = make_document()

    result = ingest_document_task(
        str(document.pk), strategy="recursive", chunk_size=80, chunk_overlap=10
    )

    document.refresh_from_db()
    assert document.ingestion_status == Document.IngestionStatus.COMPLETED
    assert document.error_message == ""
    assert result["status"] == "completed"

    chunks = list(document.chunks.order_by("chunk_index"))
    assert len(chunks) > 1
    assert result["chunks"] == len(chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.content.startswith("[slack] Metrics thread\n")
        assert chunk.token_count > 0
        assert len(chunk.embedding) == settings.EMBEDDING_DIMENSIONS
        assert chunk.search_vector is not None

    assert len(fake_embedding_provider.calls) == 1
    assert len(fake_embedding_provider.calls[0]) == len(chunks)


def test_rerun_replaces_chunks_cleanly(fake_embedding_provider):
    document = make_document()
    ingest_document_task(str(document.pk), chunk_size=80, chunk_overlap=10)
    first_pks = set(document.chunks.values_list("pk", flat=True))
    assert first_pks

    result = ingest_document_task(
        str(document.pk), chunk_size=80, chunk_overlap=10
    )

    chunks = list(document.chunks.order_by("chunk_index"))
    assert len(chunks) == result["chunks"]
    assert set(document.chunks.values_list("pk", flat=True)).isdisjoint(first_pks)
    assert DocumentChunk.objects.filter(document=document).count() == len(chunks)


def test_failure_marks_document_failed(monkeypatch):
    class ExplodingProvider:
        def embed_texts(self, texts):
            raise RuntimeError("embedding backend exploded")

        def embed_query(self, text):
            raise RuntimeError("embedding backend exploded")

    monkeypatch.setattr(
        "apps.documents.tasks.get_embedding_provider", ExplodingProvider
    )
    document = make_document()

    with pytest.raises(RuntimeError, match="embedding backend exploded"):
        ingest_document_task(str(document.pk), chunk_size=80)

    document.refresh_from_db()
    assert document.ingestion_status == Document.IngestionStatus.FAILED
    assert "embedding backend exploded" in document.error_message
    assert document.chunks.count() == 0


def test_failed_rerun_preserves_previous_chunks(
    fake_embedding_provider, monkeypatch
):
    document = make_document()
    ingest_document_task(str(document.pk), chunk_size=80, chunk_overlap=10)
    previous_count = document.chunks.count()
    assert previous_count > 0

    class ExplodingProvider:
        def embed_texts(self, texts):
            raise RuntimeError("transient outage")

        def embed_query(self, text):
            raise RuntimeError("transient outage")

    monkeypatch.setattr(
        "apps.documents.tasks.get_embedding_provider", ExplodingProvider
    )

    with pytest.raises(RuntimeError, match="transient outage"):
        ingest_document_task(str(document.pk), chunk_size=80)

    document.refresh_from_db()
    assert document.ingestion_status == Document.IngestionStatus.FAILED
    assert document.chunks.count() == previous_count


def test_delay_executes_in_eager_mode(fake_embedding_provider, eager_celery):
    document = make_document()

    ingest_document_task.delay(
        str(document.pk), strategy="recursive", chunk_size=80, chunk_overlap=10
    )

    document.refresh_from_db()
    assert document.ingestion_status == Document.IngestionStatus.COMPLETED
    assert document.chunks.exists()


def test_missing_document_is_ignored(monkeypatch):
    monkeypatch.setattr(
        "apps.documents.tasks.get_embedding_provider",
        lambda: pytest.fail("provider must not be called"),
    )

    result = ingest_document_task("999999999")

    assert result == {
        "document_id": "999999999",
        "status": "missing",
        "chunks": 0,
    }
