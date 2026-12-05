from types import SimpleNamespace

import httpx2
import openai
import pytest

from core_ai.llm import (
    UNLIMITED_MAX_TOKENS,
    DeepSeekLLMProvider,
    LLMProviderError,
    LLMTimeoutError,
    get_llm_provider,
)

REQUEST = httpx2.Request(
    "POST", "https://api.deepseek.com/chat/completions"
)


def make_completion(
    *,
    content="answer",
    model="deepseek-flash",
    prompt_tokens=10,
    completion_tokens=4,
    total_tokens=14,
):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        model=model,
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )


class FakeCompletions:
    def __init__(self, state):
        self.state = state

    def create(self, **kwargs):
        self.state["calls"].append(kwargs)
        if self.state["error"] is not None:
            raise self.state["error"]
        return self.state["response"]


class FakeOpenAIClient:
    def __init__(self, state):
        self.chat = SimpleNamespace(completions=FakeCompletions(state))


@pytest.fixture
def llm_state(monkeypatch):
    state = {
        "response": make_completion(),
        "error": None,
        "calls": [],
        "client_kwargs": None,
    }

    class FakeOpenAI:
        def __init__(self, **kwargs):
            state["client_kwargs"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions(state))

    monkeypatch.setattr("core_ai.llm.OpenAI", FakeOpenAI)
    return state


def make_provider(**overrides):
    options = {
        "api_key": "test-key",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-v4-flash",
        "temperature": 0.1,
        "max_tokens": 1024,
        "timeout": 30.0,
    }
    options.update(overrides)
    return DeepSeekLLMProvider(**options)


MESSAGES = [{"role": "user", "content": "ping"}]


def test_client_is_constructed_with_base_url_and_timeout(llm_state):
    make_provider()

    assert llm_state["client_kwargs"] == {
        "api_key": "test-key",
        "base_url": "https://api.deepseek.com",
        "timeout": 30.0,
    }


def test_generate_returns_content_usage_model_and_latency(llm_state):
    llm_state["response"] = make_completion(
        content="Grounded answer [1].",
        prompt_tokens=120,
        completion_tokens=18,
        total_tokens=138,
    )

    response = make_provider().generate(MESSAGES)

    assert response.content == "Grounded answer [1]."
    assert response.model == "deepseek-flash"
    assert response.prompt_tokens == 120
    assert response.completion_tokens == 18
    assert response.total_tokens == 138
    assert response.latency_ms >= 0
    request = llm_state["calls"][0]
    assert request["model"] == "deepseek-v4-flash"
    assert request["messages"] == MESSAGES
    assert request["temperature"] == 0.1
    assert request["max_tokens"] == 1024


def test_generate_accepts_per_call_overrides(llm_state):
    make_provider().generate(MESSAGES, temperature=0.7, max_tokens=64)

    request = llm_state["calls"][0]
    assert request["temperature"] == 0.7
    assert request["max_tokens"] == 64


def test_generate_omits_max_tokens_for_unlimited_sentinel(llm_state):
    make_provider().generate(MESSAGES, max_tokens=UNLIMITED_MAX_TOKENS)

    request = llm_state["calls"][0]
    assert "max_tokens" not in request


def test_generate_without_usage_reports_zero_tokens(llm_state):
    llm_state["response"] = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))],
        model="deepseek-flash",
    )

    response = make_provider().generate(MESSAGES)

    assert (response.prompt_tokens, response.completion_tokens) == (0, 0)
    assert response.total_tokens == 0


def test_timeout_maps_to_typed_timeout_error(llm_state):
    llm_state["error"] = openai.APITimeoutError(request=REQUEST)

    with pytest.raises(LLMTimeoutError):
        make_provider().generate(MESSAGES)


def test_connection_error_maps_to_provider_error(llm_state):
    llm_state["error"] = openai.APIConnectionError(request=REQUEST)

    with pytest.raises(LLMProviderError):
        make_provider().generate(MESSAGES)


def test_http_status_error_maps_to_provider_error(llm_state):
    llm_state["error"] = openai.APIStatusError(
        "busy",
        response=httpx2.Response(503, request=REQUEST),
        body={"error": "busy"},
    )

    with pytest.raises(LLMProviderError, match="503"):
        make_provider().generate(MESSAGES)


def test_malformed_response_raises_provider_error(llm_state):
    llm_state["response"] = SimpleNamespace(choices=[])

    with pytest.raises(LLMProviderError):
        make_provider().generate(MESSAGES)


def test_missing_api_key_raises_provider_error():
    with pytest.raises(LLMProviderError, match="DEEPSEEK_API_KEY"):
        DeepSeekLLMProvider(api_key="")


def test_injected_client_skips_openai_construction(llm_state):
    state = {
        "response": make_completion(content="injected"),
        "error": None,
        "calls": [],
    }
    provider = make_provider(
        client=FakeOpenAIClient(state), api_key=None
    )

    response = provider.generate(MESSAGES)

    assert response.content == "injected"
    assert llm_state["client_kwargs"] is None


def test_factory_reads_environment_defaults(llm_state, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://env.example")
    monkeypatch.setenv("DEEPSEEK_MODEL", "env-model")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.3")
    monkeypatch.setenv("LLM_MAX_TOKENS", "256")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "5.5")

    provider = get_llm_provider()

    assert provider.api_key == "env-key"
    assert provider.base_url == "https://env.example"
    assert provider.model == "env-model"
    assert provider.temperature == 0.3
    assert provider.max_tokens == 256
    assert provider.timeout == 5.5
    assert llm_state["client_kwargs"] == {
        "api_key": "env-key",
        "base_url": "https://env.example",
        "timeout": 5.5,
    }
