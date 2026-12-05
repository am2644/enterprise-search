"""LLM-as-a-Judge scoring for generated RAG answers.

Pure Python: this module never imports Django. The judge reuses the existing
:class:`~core_ai.llm.BaseLLMProvider` abstraction, so it works with the
DeepSeek provider (or any test double) without new transport code.

Scores are integers from 1 (very poor) to 5 (excellent):

- ``faithfulness``: every claim is supported by the retrieved context.
- ``answer_relevance``: the answer actually addresses the question.
- ``citation_accuracy``: inline citations point to passages that support the
  claims they annotate (no missing, irrelevant, or invented citations).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from core_ai.llm import UNLIMITED_MAX_TOKENS, BaseLLMProvider

# deepseek-v4-flash is a reasoning model: reasoning tokens count toward
# completion tokens, so any explicit budget can truncate the JSON. Omit
# ``max_tokens`` entirely and let the provider finish naturally.
JUDGE_MAX_TOKENS = UNLIMITED_MAX_TOKENS
JUDGE_TEMPERATURE = 0.0

JUDGE_SYSTEM_PROMPT = (
    "You are a strict evaluator of retrieval-augmented answers. "
    "Score the answer on three dimensions, each an integer from 1 (very "
    "poor) to 5 (excellent):\n"
    "- faithfulness: every claim in the answer is supported by the provided "
    "context passages, with no hallucinated or unsupported claims.\n"
    "- answer_relevance: the answer directly and completely addresses the "
    "question.\n"
    "- citation_accuracy: inline citation markers like [1] point to passages "
    "that actually support the claims beside them, and only to passages that "
    "exist in the context; missing, misplaced, or irrelevant citations lower "
    "the score.\n\n"
    "Return ONLY a JSON object with exactly these keys: "
    '{"faithfulness": <integer 1-5>, "answer_relevance": <integer 1-5>, '
    '"citation_accuracy": <integer 1-5>, "reasoning": "<short explanation>"}. '
    "Do not wrap the JSON in prose or code fences."
)

_SCORE_KEYS = ("faithfulness", "answer_relevance", "citation_accuracy")
_CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json)?\s*\n?(?P<body>.*?)\n?\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)


class JudgeError(Exception):
    """The judge returned output that could not be parsed or validated."""


@dataclass(frozen=True)
class JudgeResult:
    faithfulness: int
    answer_relevance: int
    citation_accuracy: int
    reasoning: str


def _format_context(context_chunks: Sequence[str]) -> str:
    if not context_chunks:
        return "(no context passages)"
    return "\n\n".join(
        f"[{index}] {chunk}"
        for index, chunk in enumerate(context_chunks, start=1)
    )


def _format_citations(citations: Sequence[Mapping[str, Any]]) -> str:
    if not citations:
        return "(none)"
    lines: list[str] = []
    for citation in citations:
        index = citation.get("citation_index")
        marker = f"[{index}]" if index is not None else "[-]"
        source_type = citation.get("source_type") or "unknown"
        title = citation.get("title") or "(untitled)"
        external_id = citation.get("external_id") or "unknown"
        lines.append(
            f"{marker} ({source_type}) {title} "
            f"[external_id={external_id}]"
        )
    return "\n".join(lines)


def build_judge_messages(
    query: str,
    answer: str,
    context_chunks: Sequence[str],
    citations: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Build the chat messages sent to the judge model."""
    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Answer:\n{answer or '(empty answer)'}\n\n"
        f"Context passages:\n{_format_context(context_chunks)}\n\n"
        "Citations referenced by the answer:\n"
        f"{_format_citations(citations)}\n\n"
        "Evaluate the answer now. Return only the JSON object described in "
        "the system instructions."
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _strip_code_fences(raw: str) -> str:
    match = _CODE_FENCE_PATTERN.match(raw.strip())
    if match:
        return match.group("body").strip()
    return raw.strip()


def _parse_judge_payload(raw: str) -> JudgeResult:
    text = _strip_code_fences(raw)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise JudgeError(f"Judge returned malformed JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise JudgeError("Judge response must be a JSON object")

    scores: dict[str, int] = {}
    for key in _SCORE_KEYS:
        if key not in payload:
            raise JudgeError(f"Judge response is missing {key!r}")
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise JudgeError(
                f"Judge score {key!r} must be an integer from 1 to 5, "
                f"got {value!r}"
            )
        if not 1 <= value <= 5:
            raise JudgeError(
                f"Judge score {key!r} must be between 1 and 5, got {value}"
            )
        scores[key] = value

    reasoning = payload.get("reasoning", "")
    if not isinstance(reasoning, str):
        raise JudgeError("Judge 'reasoning' must be a string")

    return JudgeResult(
        faithfulness=scores["faithfulness"],
        answer_relevance=scores["answer_relevance"],
        citation_accuracy=scores["citation_accuracy"],
        reasoning=reasoning,
    )


def evaluate_answer(
    query: str,
    answer: str,
    context_chunks: Sequence[str],
    citations: Sequence[Mapping[str, Any]],
    llm_provider: BaseLLMProvider,
) -> JudgeResult:
    """Ask the judge model to score ``answer`` against the context.

    Raises :class:`JudgeError` when the model output is malformed or a score
    falls outside 1-5. Provider/network exceptions from ``llm_provider``
    propagate unchanged.
    """
    response = llm_provider.generate(
        build_judge_messages(query, answer, context_chunks, citations),
        temperature=JUDGE_TEMPERATURE,
        max_tokens=JUDGE_MAX_TOKENS,
    )
    return _parse_judge_payload(response.content)
