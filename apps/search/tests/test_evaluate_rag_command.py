import json
from io import StringIO

import pytest
from django.contrib.postgres.search import SearchVector
from django.core.management import CommandError, call_command

from apps.documents.models import Document, DocumentChunk
from apps.search.management.commands import evaluate_rag
from apps.search.tests.conftest import FakeReranker, vector
from core_ai.eval_judge import JUDGE_SYSTEM_PROMPT
from core_ai.llm import LLMResponse
from core_ai.reranker import (
    RerankResult,
    RerankerHTTPError,
    RerankerTimeoutError,
)

pytestmark = pytest.mark.django_db

STRATEGIES = ["vector", "keyword", "hybrid", "hybrid_rerank"]


class CountingEmbeddingProvider:
    def __init__(self, query_vector):
        self.query_vector = query_vector
        self.query_calls = []

    def embed_query(self, text):
        self.query_calls.append(text)
        return list(self.query_vector)

    def embed_texts(self, texts):
        return [list(self.query_vector) for _ in texts]


class FakeLLMProvider:
    def __init__(self, judge_payload=None, judge_content=None):
        self.judge_payload = judge_payload or {
            "faithfulness": 4,
            "answer_relevance": 5,
            "citation_accuracy": 3,
            "reasoning": "Grounded in the context.",
        }
        self.judge_content = judge_content
        self.calls = []

    def generate(self, messages, temperature=None, max_tokens=None):
        self.calls.append(
            {
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if messages[0]["content"] == JUDGE_SYSTEM_PROMPT:
            content = (
                self.judge_content
                if self.judge_content is not None
                else json.dumps(self.judge_payload)
            )
            return LLMResponse(
                content=content,
                model="judge-model",
                prompt_tokens=50,
                completion_tokens=10,
                total_tokens=60,
                latency_ms=5.0,
            )
        return LLMResponse(
            content="Use the retry limit [1].",
            model="deepseek-flash",
            prompt_tokens=200,
            completion_tokens=20,
            total_tokens=220,
            latency_ms=40.0,
        )


@pytest.fixture
def seeded_corpus(db):
    doc_a = Document.objects.create(
        source_type=Document.SourceType.GITHUB,
        external_id="dsid_a",
        title="Payments runbook",
        content="zebra payment retry limit is five",
        ingestion_status=Document.IngestionStatus.COMPLETED,
    )
    doc_b = Document.objects.create(
        source_type=Document.SourceType.LINEAR,
        external_id="dsid_b",
        title="Webhook guide",
        content="zebra webhook retries use exponential backoff",
        ingestion_status=Document.IngestionStatus.COMPLETED,
    )
    chunk_a = DocumentChunk.objects.create(
        document=doc_a,
        chunk_index=0,
        content="zebra payment retry limit is five",
        embedding=vector(1.0),
    )
    chunk_b = DocumentChunk.objects.create(
        document=doc_b,
        chunk_index=0,
        content="zebra webhook retries use exponential backoff",
        embedding=vector(0.0, 1.0),
    )
    for chunk in (chunk_a, chunk_b):
        DocumentChunk.objects.filter(pk=chunk.pk).update(
            search_vector=SearchVector("content", config="english")
        )
    return doc_a, doc_b


@pytest.fixture
def questions_file(tmp_path):
    path = tmp_path / "questions.jsonl"
    questions = [
        {
            "question_id": "q1",
            "question": "zebra payment retry limit",
            "expected_doc_ids": ["dsid_a"],
        },
        {
            "question_id": "q2",
            "question": "zebra webhook backoff",
            "expected_doc_ids": ["dsid_b"],
        },
    ]
    path.write_text(
        "\n".join(json.dumps(question) for question in questions) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def providers(monkeypatch):
    embedding = CountingEmbeddingProvider(vector(1.0))
    reranker = FakeReranker(
        [
            RerankResult(index=0, relevance_score=0.9),
            RerankResult(index=1, relevance_score=0.4),
        ]
    )
    monkeypatch.setattr(
        evaluate_rag.services, "get_embedding_provider", lambda: embedding
    )
    monkeypatch.setattr(
        evaluate_rag, "get_reranker", lambda **kwargs: reranker
    )
    return embedding, reranker


def run_command(*args):
    stdout = StringIO()
    stderr = StringIO()
    call_command(
        "evaluate_rag",
        *args,
        "--request-interval",
        "0",
        stdout=stdout,
        stderr=stderr,
    )
    return stdout.getvalue(), stderr.getvalue()


def read_reports(output_dir):
    data = json.loads(
        (output_dir / "benchmark.json").read_text(encoding="utf-8")
    )
    markdown = (output_dir / "benchmark.md").read_text(encoding="utf-8")
    return data, markdown


def test_retrieval_benchmark_writes_reports_and_embeds_once_per_question(
    seeded_corpus, questions_file, providers, tmp_path
):
    embedding, _ = providers
    output_dir = tmp_path / "reports"

    stdout, _ = run_command(
        "--questions",
        str(questions_file),
        "--output-dir",
        str(output_dir),
    )

    assert embedding.query_calls == [
        "zebra payment retry limit",
        "zebra webhook backoff",
    ]
    data, markdown = read_reports(output_dir)

    config = data["config"]
    assert config["questions_evaluated"] == 2
    assert config["top_k"] == 5
    assert config["strategies"] == STRATEGIES
    assert config["generation_eval"]["enabled"] is False
    assert config["ground_truth_coverage"] == {
        "expected_documents": 2,
        "indexed_documents": 2,
        "missing_document_ids": [],
    }

    assert set(data["summary"]) == set(STRATEGIES)
    for strategy in STRATEGIES:
        summary = data["summary"][strategy]
        assert 0.0 <= summary["recall_at_k"] <= 1.0
        assert 0.0 <= summary["mrr"] <= 1.0
        assert 0.0 <= summary["ndcg_at_k"] <= 1.0
        assert set(summary["latency_ms"]) == {"mean", "p50", "p95"}
        assert summary["fallback_rate"] == 0.0
        assert summary["questions_evaluated"] == 2

    assert len(data["questions"]) == 2
    for question in data["questions"]:
        assert set(question["strategies"]) == set(STRATEGIES)
        for result in question["strategies"].values():
            retrieved = result["retrieved_doc_ids"]
            assert len(retrieved) == len(set(retrieved))
            assert result["retrieved_chunk_count"] >= len(retrieved)
            assert result["fallback_used"] is False

    # The query embedding is reused by vector, hybrid and hybrid_rerank.
    q1 = data["questions"][0]["strategies"]["vector"]
    assert q1["retrieved_doc_ids"][:2] == ["dsid_a", "dsid_b"]
    assert q1["recall_at_k"] == 1.0
    assert q1["mrr"] == 1.0
    q2 = data["questions"][1]["strategies"]["vector"]
    assert q2["mrr"] == 0.5

    assert "# Enterprise Search Benchmark" in markdown
    assert "| Strategy | Recall@5 | MRR | NDCG@5 |" in markdown
    for strategy in STRATEGIES:
        assert f"| {strategy} |" in markdown
    assert "Generation Evaluation" not in markdown
    assert "Recall@5" in stdout
    assert "Wrote JSON report" in stdout
    assert "Wrote Markdown report" in stdout


def test_retrieved_chunks_are_deduplicated_by_external_id(
    seeded_corpus, questions_file, providers, tmp_path
):
    doc_a, _ = seeded_corpus
    extra = DocumentChunk.objects.create(
        document=doc_a,
        chunk_index=1,
        content="zebra payment retry limit additional detail",
        embedding=vector(0.9),
    )
    DocumentChunk.objects.filter(pk=extra.pk).update(
        search_vector=SearchVector("content", config="english")
    )
    output_dir = tmp_path / "reports"

    run_command(
        "--questions",
        str(questions_file),
        "--output-dir",
        str(output_dir),
        "--strategies",
        "vector",
        "--limit",
        "1",
    )

    data, _ = read_reports(output_dir)
    result = data["questions"][0]["strategies"]["vector"]
    assert result["retrieved_chunk_count"] == 3
    assert result["retrieved_doc_ids"] == ["dsid_a", "dsid_b"]
    assert result["mrr"] == 1.0


def test_limit_and_top_k_are_respected(
    seeded_corpus, questions_file, providers, tmp_path
):
    embedding, _ = providers
    output_dir = tmp_path / "reports"

    run_command(
        "--questions",
        str(questions_file),
        "--output-dir",
        str(output_dir),
        "--limit",
        "1",
        "--top-k",
        "2",
    )

    assert embedding.query_calls == ["zebra payment retry limit"]
    data, markdown = read_reports(output_dir)
    assert data["config"]["questions_evaluated"] == 1
    assert data["config"]["top_k"] == 2
    assert data["config"]["limit"] == 1
    assert len(data["questions"]) == 1
    assert "| Strategy | Recall@2 | MRR | NDCG@2 |" in markdown


def test_keyword_only_runs_do_not_touch_embedding_or_reranker(
    seeded_corpus, questions_file, monkeypatch, tmp_path
):
    def fail(*args, **kwargs):
        raise AssertionError("provider should not be constructed")

    monkeypatch.setattr(
        evaluate_rag.services, "get_embedding_provider", fail
    )
    monkeypatch.setattr(evaluate_rag, "get_reranker", fail)
    output_dir = tmp_path / "reports"

    run_command(
        "--questions",
        str(questions_file),
        "--output-dir",
        str(output_dir),
        "--strategies",
        "keyword",
    )

    data, markdown = read_reports(output_dir)
    assert data["config"]["strategies"] == ["keyword"]
    assert set(data["summary"]) == {"keyword"}
    assert "| keyword |" in markdown
    assert "| vector |" not in markdown


def test_generation_eval_runs_judge_on_hybrid_rerank(
    seeded_corpus, questions_file, providers, monkeypatch, tmp_path
):
    embedding, _ = providers
    llm = FakeLLMProvider()
    monkeypatch.setattr(
        evaluate_rag, "_default_llm_provider", lambda: llm
    )
    output_dir = tmp_path / "reports"

    run_command(
        "--questions",
        str(questions_file),
        "--output-dir",
        str(output_dir),
        "--limit",
        "2",
        "--eval-generation",
        "--gen-limit",
        "1",
    )

    # Retrieval phase embeds each question once; generation reuses the cache.
    assert embedding.query_calls == [
        "zebra payment retry limit",
        "zebra webhook backoff",
    ]
    # One answer call plus one judge call per generated question.
    assert len(llm.calls) == 2
    assert llm.calls[0]["messages"][0]["content"] != JUDGE_SYSTEM_PROMPT
    assert llm.calls[1]["messages"][0]["content"] == JUDGE_SYSTEM_PROMPT
    judge_prompt = llm.calls[1]["messages"][1]["content"]
    assert "Use the retry limit [1]." in judge_prompt
    assert "zebra payment retry limit is five" in judge_prompt
    assert "[1] (github) Payments runbook" in judge_prompt

    data, markdown = read_reports(output_dir)
    generation = data["generation"]
    assert generation["enabled"] is True
    assert generation["strategy"] == "hybrid_rerank"
    assert generation["questions_evaluated"] == 1
    assert generation["questions_scored"] == 1
    assert generation["mean_scores"] == {
        "faithfulness": 4.0,
        "answer_relevance": 5.0,
        "citation_accuracy": 3.0,
    }
    assert set(generation["latency_ms"]) == {"mean", "p50", "p95"}
    row = generation["questions"][0]
    assert row["answer"] == "Use the retry limit [1]."
    assert row["citations"][0]["external_id"] == "dsid_a"
    assert row["judge"] == {
        "faithfulness": 4,
        "answer_relevance": 5,
        "citation_accuracy": 3,
        "reasoning": "Grounded in the context.",
    }

    assert "## Generation Evaluation" in markdown
    assert "| Faithfulness | 4.00 |" in markdown
    assert "Scored: 1/1" in markdown


def test_generation_judge_failure_is_recorded_without_crashing(
    seeded_corpus, questions_file, providers, monkeypatch, tmp_path
):
    llm = FakeLLMProvider(judge_content="not json at all")
    monkeypatch.setattr(
        evaluate_rag, "_default_llm_provider", lambda: llm
    )
    output_dir = tmp_path / "reports"

    _, stderr = run_command(
        "--questions",
        str(questions_file),
        "--output-dir",
        str(output_dir),
        "--limit",
        "1",
        "--eval-generation",
        "--gen-limit",
        "1",
    )

    data, markdown = read_reports(output_dir)
    generation = data["generation"]
    assert generation["questions_evaluated"] == 1
    assert generation["questions_scored"] == 0
    assert generation["mean_scores"] == {
        "faithfulness": 0.0,
        "answer_relevance": 0.0,
        "citation_accuracy": 0.0,
    }
    assert "malformed JSON" in generation["questions"][0]["error"]
    assert "Generation eval failed for q1" in stderr
    assert "Scored: 0/1" in markdown


def test_fallback_rate_reflects_reranker_degradation(
    seeded_corpus, questions_file, providers, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        evaluate_rag,
        "get_reranker",
        lambda **kwargs: FakeReranker(
            error=RerankerTimeoutError("reranker timed out")
        ),
    )
    output_dir = tmp_path / "reports"

    run_command(
        "--questions",
        str(questions_file),
        "--output-dir",
        str(output_dir),
        "--strategies",
        "hybrid_rerank",
    )

    data, _ = read_reports(output_dir)
    assert data["summary"]["hybrid_rerank"]["fallback_rate"] == 1.0
    assert all(
        row["strategies"]["hybrid_rerank"]["fallback_used"] is True
        for row in data["questions"]
    )


def test_unknown_strategy_raises_command_error(questions_file, tmp_path):
    with pytest.raises(CommandError, match="Unknown strategies: bogus"):
        run_command(
            "--questions",
            str(questions_file),
            "--output-dir",
            str(tmp_path / "reports"),
            "--strategies",
            "bogus",
        )


def test_malformed_questions_file_raises_command_error(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text("{not valid json}\n", encoding="utf-8")

    with pytest.raises(CommandError, match="invalid JSON"):
        run_command(
            "--questions",
            str(path),
            "--output-dir",
            str(tmp_path / "reports"),
        )


class FlakyReranker:
    def __init__(self, statuses=None):
        self.statuses = list(statuses or [])
        self.calls = []

    def rerank(self, query, documents, top_n):
        self.calls.append(
            {"query": query, "documents": list(documents), "top_n": top_n}
        )
        if self.statuses:
            raise RerankerHTTPError(self.statuses.pop(0), "rate limited")
        return [RerankResult(index=0, relevance_score=0.9)]


def test_retrying_reranker_backs_off_on_429():
    sleeps = []
    inner = FlakyReranker([429, 429])
    reranker = evaluate_rag.RetryingReranker(
        inner,
        max_retries=3,
        base_delay=1.0,
        sleep_func=sleeps.append,
    )

    results = reranker.rerank("q", ["a", "b"], 1)

    assert results == [RerankResult(index=0, relevance_score=0.9)]
    assert len(inner.calls) == 3
    assert sleeps == [1.0, 2.0]
    assert [event["delay_seconds"] for event in reranker.retry_events] == [
        1.0,
        2.0,
    ]
    assert all(
        event["status_code"] == 429 for event in reranker.retry_events
    )


def test_retrying_reranker_does_not_retry_other_4xx():
    sleeps = []
    inner = FlakyReranker([400])
    reranker = evaluate_rag.RetryingReranker(
        inner, max_retries=3, sleep_func=sleeps.append
    )

    with pytest.raises(RerankerHTTPError):
        reranker.rerank("q", ["a"], 1)

    assert len(inner.calls) == 1
    assert sleeps == []
    assert reranker.retry_events == []


def test_retrying_reranker_gives_up_after_max_retries():
    sleeps = []
    inner = FlakyReranker([429, 429, 429])
    reranker = evaluate_rag.RetryingReranker(
        inner,
        max_retries=2,
        base_delay=0.0,
        sleep_func=sleeps.append,
    )

    with pytest.raises(RerankerHTTPError):
        reranker.rerank("q", ["a"], 1)

    assert len(inner.calls) == 3
    assert sleeps == [0.0, 0.0]
    assert len(reranker.retry_events) == 2


def test_cached_reranker_reuses_identical_requests():
    inner = FlakyReranker()
    cached = evaluate_rag.CachedReranker(inner)

    first = cached.rerank("q", ["a", "b"], 2)
    second = cached.rerank("q", ["a", "b"], 2)

    assert first == second
    assert len(inner.calls) == 1

    cached.rerank("q", ["a"], 2)
    assert len(inner.calls) == 2
