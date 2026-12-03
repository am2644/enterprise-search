import pytest
from django.conf import settings


class FakeEmbeddingProvider:
    def __init__(self, dimensions=None):
        self.dimensions = dimensions or settings.EMBEDDING_DIMENSIONS
        self.calls = []

    def embed_texts(self, texts):
        self.calls.append(list(texts))
        return [[0.01] * self.dimensions for _ in texts]

    def embed_query(self, text):
        return [0.01] * self.dimensions


@pytest.fixture
def fake_embedding_provider(monkeypatch):
    provider = FakeEmbeddingProvider()
    monkeypatch.setattr(
        "apps.documents.tasks.get_embedding_provider", lambda: provider
    )
    return provider
