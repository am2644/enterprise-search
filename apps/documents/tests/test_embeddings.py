from types import SimpleNamespace

import pytest

from core_ai.embeddings import (
    BaseEmbeddingProvider,
    OpenAIEmbeddingProvider,
    get_embedding_provider,
)


class FakeEmbeddingsAPI:
    def __init__(self, dimensions, error=None):
        self.dimensions = dimensions
        self.error = error
        self.calls = []

    def create(self, *, model, input, encoding_format):
        self.calls.append(
            {
                "model": model,
                "input": list(input),
                "encoding_format": encoding_format,
            }
        )
        if self.error is not None:
            raise self.error
        data = [
            SimpleNamespace(index=index, embedding=[float(len(text))] * self.dimensions)
            for index, text in enumerate(input)
        ]
        return SimpleNamespace(data=data)


class FakeClient:
    def __init__(self, dimensions, error=None):
        self.embeddings = FakeEmbeddingsAPI(dimensions, error=error)


def make_provider(settings, dimensions=8, batch_size=2, error=None):
    settings.EMBEDDING_DIMENSIONS = dimensions
    client = FakeClient(dimensions, error=error)
    provider = OpenAIEmbeddingProvider(
        client=client, model="test-embedding-model", batch_size=batch_size
    )
    return provider, client


def test_openai_provider_is_a_base_provider(settings):
    provider, _ = make_provider(settings)
    assert isinstance(provider, BaseEmbeddingProvider)


def test_embed_texts_batches_requests(settings):
    provider, client = make_provider(settings, dimensions=8, batch_size=2)

    vectors = provider.embed_texts(["a", "bb", "ccc", "dddd", "eeeee"])

    assert [len(call["input"]) for call in client.embeddings.calls] == [2, 2, 1]
    assert all(call["model"] == "test-embedding-model" for call in client.embeddings.calls)
    assert all(call["encoding_format"] == "float" for call in client.embeddings.calls)
    assert len(vectors) == 5
    assert all(len(vector) == 8 for vector in vectors)
    # Fake vectors encode len(text) so order preservation is observable.
    assert [vector[0] for vector in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_embed_texts_with_empty_input_makes_no_calls(settings):
    provider, client = make_provider(settings)

    assert provider.embed_texts([]) == []
    assert client.embeddings.calls == []


def test_embed_query_returns_single_vector(settings):
    provider, client = make_provider(settings, dimensions=8)

    vector = provider.embed_query("aaa")

    assert vector == [3.0] * 8
    assert len(client.embeddings.calls) == 1
    assert client.embeddings.calls[0]["input"] == ["aaa"]


def test_dimension_mismatch_raises(settings):
    provider, _ = make_provider(settings, dimensions=8)
    # An API returning the wrong width must fail loudly.
    provider.client = FakeClient(dimensions=4)

    with pytest.raises(ValueError, match="Expected 8-dim embeddings"):
        provider.embed_texts(["hello"])


def test_api_errors_propagate(settings):
    provider, _ = make_provider(settings, error=RuntimeError("rate limited"))

    with pytest.raises(RuntimeError, match="rate limited"):
        provider.embed_texts(["hello"])


def test_provider_reads_settings_when_no_client_given(settings, monkeypatch):
    settings.EMBEDDING_DIMENSIONS = 1536
    settings.OPENAI_API_KEY = "sk-test"
    settings.OPENAI_BASE_URL = "https://api.example.com/v1"
    settings.OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return FakeClient(dimensions=1536)

    monkeypatch.setattr("core_ai.embeddings.OpenAI", fake_openai)

    provider = OpenAIEmbeddingProvider()

    assert provider.model == "text-embedding-3-small"
    assert captured["api_key"] == "sk-test"
    assert captured["base_url"] == "https://api.example.com/v1"
    assert captured["max_retries"] >= 1


def test_factory_returns_openai_provider(settings, monkeypatch):
    settings.OPENAI_API_KEY = "sk-test"
    monkeypatch.setattr(
        "core_ai.embeddings.OpenAI", lambda **kwargs: FakeClient(dimensions=1536)
    )

    provider = get_embedding_provider()

    assert isinstance(provider, OpenAIEmbeddingProvider)
