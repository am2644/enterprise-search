import json
from dataclasses import FrozenInstanceError

import pytest

from core_ai.eval_judge import (
    JUDGE_MAX_TOKENS,
    JUDGE_SYSTEM_PROMPT,
    JudgeError,
    JudgeResult,
    evaluate_answer,
)
from core_ai.llm import LLMProviderError, LLMResponse

VALID_PAYLOAD = {
    "faithfulness": 4,
    "answer_relevance": 5,
    "citation_accuracy": 3,
    "reasoning": "Grounded in the context but one citation is missing.",
}

CONTEXT = [
    "The payment retry limit is five.",
    "Webhooks use exponential backoff.",
]
CITATIONS = [
    {
        "citation_index": 1,
        "external_id": "slack-1",
        "source_type": "slack",
        "title": "Payments runbook",
    }
]


class FakeLLMProvider:
    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.calls = []

    def generate(self, messages, temperature=None, max_tokens=None):
        self.calls.append(
            {
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.error is not None:
            raise self.error
        return LLMResponse(
            content=self.content or "",
            model="judge-model",
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            latency_ms=12.0,
        )


def evaluate(content, *, context=CONTEXT, citations=CITATIONS):
    provider = FakeLLMProvider(content=content)
    result = evaluate_answer(
        "What is the retry limit?",
        "The retry limit is five [1].",
        context,
        citations,
        provider,
    )
    return result, provider


def test_valid_json_is_parsed_and_scores_validated():
    result, provider = evaluate(json.dumps(VALID_PAYLOAD))

    assert result == JudgeResult(
        faithfulness=4,
        answer_relevance=5,
        citation_accuracy=3,
        reasoning=VALID_PAYLOAD["reasoning"],
    )
    assert isinstance(result, JudgeResult)
    call = provider.calls[0]
    assert call["temperature"] == 0.0
    assert call["max_tokens"] == JUDGE_MAX_TOKENS
    assert call["messages"][0] == {
        "role": "system",
        "content": JUDGE_SYSTEM_PROMPT,
    }
    user_prompt = call["messages"][1]["content"]
    assert "What is the retry limit?" in user_prompt
    assert "The retry limit is five [1]." in user_prompt
    assert "[1] The payment retry limit is five." in user_prompt
    assert "[2] Webhooks use exponential backoff." in user_prompt
    assert (
        "[1] (slack) Payments runbook [external_id=slack-1]" in user_prompt
    )


@pytest.mark.parametrize(
    "content",
    [
        "```json\n" + json.dumps(VALID_PAYLOAD) + "\n```",
        "```\n" + json.dumps(VALID_PAYLOAD) + "\n```",
    ],
    ids=["fenced-json", "fenced-plain"],
)
def test_markdown_code_fences_are_stripped(content):
    result, _ = evaluate(content)
    assert result.faithfulness == 4
    assert result.answer_relevance == 5
    assert result.citation_accuracy == 3


def test_malformed_json_raises_judge_error():
    with pytest.raises(JudgeError, match="malformed JSON"):
        evaluate("scores: faithfulness=4")


def test_non_object_json_raises_judge_error():
    with pytest.raises(JudgeError, match="must be a JSON object"):
        evaluate(json.dumps([1, 2, 3]))


def test_missing_score_key_raises_judge_error():
    payload = dict(VALID_PAYLOAD)
    del payload["citation_accuracy"]
    with pytest.raises(JudgeError, match="missing 'citation_accuracy'"):
        evaluate(json.dumps(payload))


@pytest.mark.parametrize("score", [0, 6, -1])
def test_out_of_range_scores_raise_judge_error(score):
    payload = dict(VALID_PAYLOAD, faithfulness=score)
    with pytest.raises(JudgeError, match="between 1 and 5"):
        evaluate(json.dumps(payload))


@pytest.mark.parametrize("score", [4.5, "4", True, None])
def test_non_integer_scores_raise_judge_error(score):
    payload = dict(VALID_PAYLOAD, answer_relevance=score)
    with pytest.raises(JudgeError, match="must be an integer"):
        evaluate(json.dumps(payload))


def test_non_string_reasoning_raises_judge_error():
    payload = dict(VALID_PAYLOAD, reasoning={"why": "no"})
    with pytest.raises(JudgeError, match="'reasoning' must be a string"):
        evaluate(json.dumps(payload))


def test_missing_reasoning_defaults_to_empty_string():
    payload = dict(VALID_PAYLOAD)
    del payload["reasoning"]
    result, _ = evaluate(json.dumps(payload))
    assert result.reasoning == ""


def test_empty_context_and_citations_render_placeholders():
    result, provider = evaluate(
        json.dumps(VALID_PAYLOAD), context=[], citations=[]
    )
    assert result.faithfulness == 4
    user_prompt = provider.calls[0]["messages"][1]["content"]
    assert "(no context passages)" in user_prompt
    assert "Citations referenced by the answer:\n(none)" in user_prompt


def test_llm_provider_errors_propagate():
    provider = FakeLLMProvider(error=LLMProviderError("judge unavailable"))
    with pytest.raises(LLMProviderError, match="judge unavailable"):
        evaluate_answer(
            "question", "answer", CONTEXT, CITATIONS, provider
        )


def test_judge_result_is_frozen():
    result = JudgeResult(
        faithfulness=1,
        answer_relevance=2,
        citation_accuracy=3,
        reasoning="r",
    )
    with pytest.raises(FrozenInstanceError):
        result.faithfulness = 5
