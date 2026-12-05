import httpx
import pytest

from core_ai.reranker import (
    AvalAIReranker,
    BaseReranker,
    RerankResult,
    RerankerHTTPError,
    RerankerNetworkError,
    RerankerResponseError,
    RerankerTimeoutError,
    get_reranker,
)

VALID_PAYLOAD = {
    "id": "1b9e62b4-bd8e-4647-937d-1e1a8bb7f8eb",
    "results": [
        {"index": 2, "relevance_score": 0.875},
        {"index": 0, "relevance_score": 0.12},
    ],
}


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload
        self.text = "" if payload is None else str(payload)

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class FakeHTTPClient:
    def __init__(self, state):
        self.state = state

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def post(self, url, *, json, headers):
        self.state["requests"].append(
            {"url": url, "json": json, "headers": headers}
        )
        if self.state["error"] is not None:
            raise self.state["error"]
        return self.state["response"]


@pytest.fixture
def http_state(monkeypatch):
    state = {"response": None, "error": None, "requests": [], "timeout": None}

    def make_client(*, timeout):
        state["timeout"] = timeout
        return FakeHTTPClient(state)

    monkeypatch.setattr("core_ai.reranker.httpx.Client", make_client)
    return state


def make_reranker(**overrides):
    options = {
        "api_key": "test-key",
        "base_url": "https://api.avalai.ir/v1",
        "model": "cohere-rerank-v4.0-fast",
        "timeout": 10.0,
    }
    options.update(overrides)
    return AvalAIReranker(**options)


def test_successful_rerank_maps_indices_and_sends_contract(http_state):
    http_state["response"] = FakeResponse(payload=VALID_PAYLOAD)

    results = make_reranker().rerank("payment timeout", ["d0", "d1", "d2"], top_n=2)

    assert results == [
        RerankResult(index=2, relevance_score=0.875),
        RerankResult(index=0, relevance_score=0.12),
    ]
    request = http_state["requests"][0]
    assert request["url"] == "https://api.avalai.ir/v1/rerank"
    assert request["json"] == {
        "model": "cohere-rerank-v4.0-fast",
        "query": "payment timeout",
        "documents": ["d0", "d1", "d2"],
        "top_n": 2,
    }
    assert request["headers"]["Authorization"] == "Bearer test-key"
    assert http_state["timeout"] == 10.0


def test_results_are_sorted_by_score(http_state):
    http_state["response"] = FakeResponse(
        payload={
            "results": [
                {"index": 0, "relevance_score": 0.1},
                {"index": 1, "relevance_score": 0.9},
            ]
        }
    )

    results = make_reranker().rerank("q", ["d0", "d1"], top_n=2)

    assert results == [
        RerankResult(index=1, relevance_score=0.9),
        RerankResult(index=0, relevance_score=0.1),
    ]


def test_out_of_range_indices_are_dropped(http_state):
    http_state["response"] = FakeResponse(
        payload={
            "results": [
                {"index": 99, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.5},
            ]
        }
    )

    results = make_reranker().rerank("q", ["d0"], top_n=1)

    assert results == [RerankResult(index=0, relevance_score=0.5)]


def test_top_n_is_clamped_to_document_count(http_state):
    http_state["response"] = FakeResponse(payload=VALID_PAYLOAD)

    make_reranker().rerank("q", ["d0"], top_n=5)

    assert http_state["requests"][0]["json"]["top_n"] == 1


def test_empty_documents_short_circuit_without_http(http_state):
    assert make_reranker().rerank("q", [], top_n=3) == []
    assert http_state["requests"] == []


def test_base_url_already_containing_rerank_is_not_doubled(http_state):
    http_state["response"] = FakeResponse(payload=VALID_PAYLOAD)

    reranker = make_reranker(base_url="https://api.avalai.ir/v1/rerank")
    reranker.rerank("q", ["d0"], top_n=1)

    assert http_state["requests"][0]["url"] == "https://api.avalai.ir/v1/rerank"
    assert reranker.endpoint == "https://api.avalai.ir/v1/rerank"


def test_http_503_raises_server_error(http_state):
    http_state["response"] = FakeResponse(status_code=503, payload={"error": "busy"})

    with pytest.raises(RerankerHTTPError) as excinfo:
        make_reranker().rerank("q", ["d0"], top_n=1)

    assert excinfo.value.status_code == 503
    assert excinfo.value.is_server_error is True


def test_http_400_raises_non_server_error(http_state):
    http_state["response"] = FakeResponse(status_code=400, payload={"error": "bad"})

    with pytest.raises(RerankerHTTPError) as excinfo:
        make_reranker().rerank("q", ["d0"], top_n=1)

    assert excinfo.value.status_code == 400
    assert excinfo.value.is_server_error is False


def test_timeout_raises_typed_error(http_state):
    http_state["error"] = httpx.TimeoutException("timed out")

    with pytest.raises(RerankerTimeoutError):
        make_reranker().rerank("q", ["d0"], top_n=1)


def test_network_error_raises_typed_error(http_state):
    http_state["error"] = httpx.ConnectError("connection refused")

    with pytest.raises(RerankerNetworkError):
        make_reranker().rerank("q", ["d0"], top_n=1)


@pytest.mark.parametrize(
    "payload",
    [None, {"id": "x"}, {"results": [{"index": "not-an-int"}]}],
)
def test_malformed_responses_raise_response_error(http_state, payload):
    http_state["response"] = FakeResponse(payload=payload)

    with pytest.raises(RerankerResponseError):
        make_reranker().rerank("q", ["d0"], top_n=1)


def test_factory_uses_explicit_configuration():
    reranker = get_reranker(
        api_key="explicit-key",
        base_url="https://example.com/v1",
        model="custom-model",
        timeout=3.5,
    )

    assert isinstance(reranker, AvalAIReranker)
    assert isinstance(reranker, BaseReranker)
    assert reranker.endpoint == "https://example.com/v1/rerank"
    assert reranker.api_key == "explicit-key"
    assert reranker.model == "custom-model"
    assert reranker.timeout == 3.5


def test_factory_reads_environment_defaults(monkeypatch):
    monkeypatch.setenv("RERANK_API_KEY", "env-key")
    monkeypatch.setenv("RERANK_BASE_URL", "https://env.example/v1")
    monkeypatch.setenv("RERANK_MODEL", "env-model")
    monkeypatch.setenv("RERANK_TIMEOUT_SECONDS", "2.5")

    reranker = get_reranker()

    assert reranker.api_key == "env-key"
    assert reranker.endpoint == "https://env.example/v1/rerank"
    assert reranker.model == "env-model"
    assert reranker.timeout == 2.5
