import itertools

import pytest
from django.conf import settings
from django.contrib.postgres.search import SearchVector

from apps.documents.models import Document, DocumentChunk


def vector(*components: float) -> list[float]:
    """Build an embedding padded with zeros to the configured width."""
    padding = settings.EMBEDDING_DIMENSIONS - len(components)
    return list(components) + [0.0] * padding


class FakeQueryEmbeddingProvider:
    def __init__(self, query_vector):
        self.query_vector = query_vector
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return list(self.query_vector)

    def embed_texts(self, texts):
        return [list(self.query_vector) for _ in texts]


class FakeReranker:
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.calls = []

    def rerank(self, query, documents, top_n):
        self.calls.append(
            {"query": query, "documents": list(documents), "top_n": top_n}
        )
        if self.error is not None:
            raise self.error
        return self.results[:top_n]


@pytest.fixture
def document_factory(db):
    counter = itertools.count(1)

    def create(
        *,
        source_type=Document.SourceType.SLACK,
        content="document content",
        title="Document",
        status=Document.IngestionStatus.COMPLETED,
    ):
        return Document.objects.create(
            source_type=source_type,
            external_id=f"doc-{next(counter)}",
            title=title,
            content=content,
            ingestion_status=status,
        )

    return create


@pytest.fixture
def chunk_factory(db):
    counter = itertools.count(0)

    def create(document, *, content, embedding=None):
        chunk = DocumentChunk.objects.create(
            document=document,
            chunk_index=next(counter),
            content=content,
            embedding=embedding,
        )
        DocumentChunk.objects.filter(pk=chunk.pk).update(
            search_vector=SearchVector("content", config="english")
        )
        chunk.refresh_from_db()
        return chunk

    return create


@pytest.fixture
def install_embedding_provider(monkeypatch):
    """Patch the engine's embedding factory with a deterministic fake."""

    def install(query_vector):
        provider = FakeQueryEmbeddingProvider(query_vector)
        monkeypatch.setattr(
            "apps.search.services.get_embedding_provider", lambda: provider
        )
        return provider

    return install
