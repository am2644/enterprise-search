"""Benchmark retrieval strategies, and optionally RAG generation quality.

Usage examples::

    python manage.py evaluate_rag --limit 5
    python manage.py evaluate_rag
    python manage.py evaluate_rag --eval-generation --gen-limit 20

The retrieval benchmark scores ``vector``, ``keyword``, ``hybrid`` and
``hybrid_rerank`` at document level: retrieved chunks are mapped to
``Document.external_id`` and deduplicated (keeping each document's
best-ranked chunk) before Recall@K, MRR and NDCG@K are computed.

Query embeddings are cached per question for the whole run, so a question is
embedded once even though ``vector``, ``hybrid`` and ``hybrid_rerank`` all
need it. Each embedding-dependent strategy's latency includes the one-time
embedding cost for a fair end-to-end comparison.

Reports are written to ``eval_results/benchmark.json`` (machine-readable) and
``eval_results/benchmark.md`` (README-ready summary table).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.documents.models import Document
from apps.search import services
from core_ai.embeddings import BaseEmbeddingProvider
from core_ai.eval_judge import JudgeError, evaluate_answer
from core_ai.eval_metrics import (
    average_metrics,
    compute_latency_stats,
    deduplicate_doc_ids,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from core_ai.llm import BaseLLMProvider, LLMError, get_llm_provider
from core_ai.reranker import (
    BaseReranker,
    RerankResult,
    RerankerHTTPError,
    get_reranker,
)

EMBEDDING_STRATEGIES = frozenset(
    {
        services.STRATEGY_VECTOR,
        services.STRATEGY_HYBRID,
        services.STRATEGY_HYBRID_RERANK,
    }
)
JUDGE_KEYS = ("faithfulness", "answer_relevance", "citation_accuracy")


@dataclass(frozen=True)
class EvalQuestion:
    question_id: str
    text: str
    expected_doc_ids: frozenset[str]


class RequestPacer:
    """Enforce a minimum interval between single-threaded provider requests."""

    def __init__(self, min_interval_seconds: float = 0.0) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative")
        self.min_interval_seconds = min_interval_seconds
        self._last_request = 0.0

    def wait(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        now = time.monotonic()
        delay = self._last_request + self.min_interval_seconds - now
        if delay > 0:
            time.sleep(delay)
        self._last_request = time.monotonic()


class CachedEmbeddingProvider(BaseEmbeddingProvider):
    """Memoize query embeddings (and their latency) for one benchmark run."""

    def __init__(
        self,
        provider: BaseEmbeddingProvider,
        *,
        pacer: RequestPacer | None = None,
    ) -> None:
        self._provider = provider
        self._pacer = pacer
        self._vectors: dict[str, list[float]] = {}
        self._latencies_ms: dict[str, float] = {}

    def embed_query(self, text: str) -> list[float]:
        if text not in self._vectors:
            if self._pacer is not None:
                self._pacer.wait()
            start = time.perf_counter()
            vector = self._provider.embed_query(text)
            self._latencies_ms[text] = (time.perf_counter() - start) * 1000.0
            self._vectors[text] = list(vector)
        return list(self._vectors[text])

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self._provider.embed_texts(texts)

    def has_cached(self, text: str) -> bool:
        return text in self._vectors

    def cached_latency_ms(self, text: str) -> float:
        return self._latencies_ms.get(text, 0.0)


class RetryingReranker(BaseReranker):
    """Retry HTTP 429 (rate limit) responses with exponential backoff.

    Other failures keep the production policy: timeouts/network errors/5xx
    degrade to RRF inside ``hybrid_rerank_search`` and 4xx errors propagate.
    Retry events are recorded so the benchmark report can show throttling.
    """

    def __init__(
        self,
        reranker: BaseReranker,
        *,
        pacer: RequestPacer | None = None,
        max_retries: int = 5,
        base_delay: float = 5.0,
        max_delay: float = 60.0,
        sleep_func=time.sleep,
    ) -> None:
        self._reranker = reranker
        self._pacer = pacer
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep_func
        self.retry_events: list[dict[str, Any]] = []

    def rerank(
        self, query: str, documents: list[str], top_n: int
    ) -> list[RerankResult]:
        for attempt in range(self.max_retries + 1):
            if self._pacer is not None:
                self._pacer.wait()
            try:
                return self._reranker.rerank(query, documents, top_n)
            except RerankerHTTPError as exc:
                if exc.status_code != 429 or attempt >= self.max_retries:
                    raise
                delay = min(self.base_delay * (2**attempt), self.max_delay)
                self.retry_events.append(
                    {
                        "query": query[:120],
                        "attempt": attempt + 1,
                        "status_code": exc.status_code,
                        "delay_seconds": delay,
                    }
                )
                self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover


class CachedReranker(BaseReranker):
    """Memoize rerank calls so generation reuses retrieval-phase results."""

    def __init__(self, reranker: BaseReranker) -> None:
        self._reranker = reranker
        self._cache: dict[tuple[str, tuple[str, ...], int], list[RerankResult]] = {}

    def rerank(
        self, query: str, documents: list[str], top_n: int
    ) -> list[RerankResult]:
        key = (query, tuple(documents), top_n)
        if key not in self._cache:
            self._cache[key] = list(
                self._reranker.rerank(query, documents, top_n)
            )
        return list(self._cache[key])


def _resolve_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path(settings.BASE_DIR) / path
    return path


def load_questions(path: Path, limit: int | None = None) -> list[EvalQuestion]:
    """Load and validate the JSONL question set."""
    if not path.is_file():
        raise CommandError(f"Questions file not found: {path}")

    questions: list[EvalQuestion] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CommandError(
                    f"{path}:{line_number}: invalid JSON ({exc})"
                ) from exc
            if not isinstance(payload, dict):
                raise CommandError(
                    f"{path}:{line_number}: expected a JSON object"
                )
            text = payload.get("question")
            if not isinstance(text, str) or not text.strip():
                raise CommandError(
                    f"{path}:{line_number}: missing non-empty 'question'"
                )
            expected = payload.get("expected_doc_ids")
            if not isinstance(expected, list) or not all(
                isinstance(item, str) for item in expected
            ):
                raise CommandError(
                    f"{path}:{line_number}: 'expected_doc_ids' must be a "
                    "list of strings"
                )
            question_id = payload.get("question_id") or f"line-{line_number}"
            questions.append(
                EvalQuestion(
                    question_id=str(question_id),
                    text=text.strip(),
                    expected_doc_ids=frozenset(expected),
                )
            )
            if limit is not None and len(questions) >= limit:
                break

    if not questions:
        raise CommandError(f"No questions found in {path}")
    return questions


def _parse_strategies(raw: str) -> list[str]:
    requested = [part.strip() for part in raw.split(",") if part.strip()]
    if not requested:
        raise CommandError("--strategies must contain at least one strategy")
    invalid = [item for item in requested if item not in services.STRATEGIES]
    if invalid:
        raise CommandError(
            f"Unknown strategies: {', '.join(invalid)}; expected one of "
            f"{', '.join(services.STRATEGIES)}"
        )
    ordered: list[str] = []
    for strategy in requested:
        if strategy not in ordered:
            ordered.append(strategy)
    return ordered


def _retrieve(
    strategy: str,
    query: str,
    *,
    top_k: int,
    embedding_provider: CachedEmbeddingProvider | None,
    reranker: BaseReranker | None,
) -> tuple[list, bool, float]:
    # Capture cache state before the call: a miss means this strategy pays the
    # embedding inside its timed window; a hit means it must add the stored
    # embedding time for a comparable latency.
    add_cached_embedding_ms = (
        strategy in EMBEDDING_STRATEGIES
        and embedding_provider is not None
        and embedding_provider.has_cached(query)
    )
    start = time.perf_counter()
    if strategy == services.STRATEGY_VECTOR:
        hits = services.vector_search(
            query, top_k=top_k, embedding_provider=embedding_provider
        )
        fallback_used = False
    elif strategy == services.STRATEGY_KEYWORD:
        hits = services.keyword_search(query, top_k=top_k)
        fallback_used = False
    elif strategy == services.STRATEGY_HYBRID:
        hits = services.hybrid_search(
            query, top_k=top_k, embedding_provider=embedding_provider
        )
        fallback_used = False
    elif strategy == services.STRATEGY_HYBRID_RERANK:
        hits, fallback_used = services.hybrid_rerank_search(
            query,
            top_k=top_k,
            embedding_provider=embedding_provider,
            reranker=reranker,
        )
    else:  # pragma: no cover - guarded by _parse_strategies
        raise CommandError(f"Unknown strategy: {strategy}")

    latency_ms = (time.perf_counter() - start) * 1000.0
    if add_cached_embedding_ms:
        latency_ms += embedding_provider.cached_latency_ms(query)
    return hits, fallback_used, latency_ms


def _score_retrieval(
    strategy: str,
    question: EvalQuestion,
    *,
    top_k: int,
    embedding_provider: CachedEmbeddingProvider | None,
    reranker: BaseReranker | None,
) -> dict[str, Any]:
    hits, fallback_used, latency_ms = _retrieve(
        strategy,
        question.text,
        top_k=top_k,
        embedding_provider=embedding_provider,
        reranker=reranker,
    )
    doc_ids = deduplicate_doc_ids([hit.external_id for hit in hits])
    return {
        "retrieved_doc_ids": doc_ids,
        "retrieved_chunk_count": len(hits),
        "recall_at_k": recall_at_k(
            doc_ids, question.expected_doc_ids, top_k
        ),
        "mrr": reciprocal_rank(doc_ids, question.expected_doc_ids, top_k),
        "ndcg_at_k": ndcg_at_k(
            doc_ids, question.expected_doc_ids, top_k
        ),
        "latency_ms": round(latency_ms, 3),
        "fallback_used": fallback_used,
    }


def _summarize_strategy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "recall_at_k": average_metrics(rows, ["recall_at_k"])["recall_at_k"],
        "mrr": average_metrics(rows, ["mrr"])["mrr"],
        "ndcg_at_k": average_metrics(rows, ["ndcg_at_k"])["ndcg_at_k"],
        "latency_ms": compute_latency_stats(
            [row["latency_ms"] for row in rows]
        ),
        "fallback_rate": average_metrics(rows, ["fallback_used"])[
            "fallback_used"
        ],
        "questions_evaluated": len(rows),
    }


def _ground_truth_coverage(
    questions: list[EvalQuestion],
) -> dict[str, Any]:
    expected = sorted(
        {doc_id for question in questions for doc_id in question.expected_doc_ids}
    )
    if not expected:
        return {
            "expected_documents": 0,
            "indexed_documents": 0,
            "missing_document_ids": [],
        }
    indexed = set(
        Document.objects.filter(
            external_id__in=expected,
            ingestion_status=Document.IngestionStatus.COMPLETED,
        ).values_list("external_id", flat=True)
    )
    missing = [doc_id for doc_id in expected if doc_id not in indexed]
    return {
        "expected_documents": len(expected),
        "indexed_documents": len(expected) - len(missing),
        "missing_document_ids": missing,
    }


def _default_llm_provider() -> BaseLLMProvider:
    return get_llm_provider(
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=settings.DEEPSEEK_BASE_URL,
        model=settings.DEEPSEEK_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        timeout=settings.LLM_TIMEOUT_SECONDS,
    )


def _judge_mean_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    judgments = [row["judge"] for row in rows if "judge" in row]
    if not judgments:
        return {key: 0.0 for key in JUDGE_KEYS}
    return average_metrics(judgments, JUDGE_KEYS)


def _format_summary_table(
    summary: dict[str, dict[str, Any]],
    strategies: list[str],
    top_k: int,
) -> str:
    headers = [
        "Strategy",
        f"Recall@{top_k}",
        "MRR",
        f"NDCG@{top_k}",
        "Mean ms",
        "P95 ms",
        "Fallback",
    ]
    body: list[list[str]] = []
    for strategy in strategies:
        metrics = summary[strategy]
        body.append(
            [
                strategy,
                f"{metrics['recall_at_k']:.4f}",
                f"{metrics['mrr']:.4f}",
                f"{metrics['ndcg_at_k']:.4f}",
                f"{metrics['latency_ms']['mean']:.1f}",
                f"{metrics['latency_ms']['p95']:.1f}",
                f"{metrics['fallback_rate'] * 100:.1f}%",
            ]
        )
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in body))
        for index in range(len(headers))
    ]

    def render(cells: list[str]) -> str:
        return "  ".join(
            cell.ljust(widths[index])
            for index, cell in enumerate(cells)
        )

    lines = [render(headers), "  ".join("-" * width for width in widths)]
    lines.extend(render(row) for row in body)
    return "\n".join(lines)


def _render_markdown(report: dict[str, Any]) -> str:
    config = report["config"]
    summary = report["summary"]
    top_k = config["top_k"]
    coverage = config["ground_truth_coverage"]
    strategies = config["strategies"]

    lines = [
        "# Enterprise Search Benchmark",
        "",
        f"Generated: {config['generated_at']}  ",
        f"Questions: {config['questions_evaluated']} | Top-K: {top_k} | "
        f"Gold documents indexed: {coverage['indexed_documents']}/"
        f"{coverage['expected_documents']}",
        "",
        "## Retrieval Strategies",
        "",
        f"| Strategy | Recall@{top_k} | MRR | NDCG@{top_k} | "
        "Mean Latency (ms) | P95 Latency (ms) | Fallback Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for strategy in strategies:
        metrics = summary[strategy]
        lines.append(
            f"| {strategy} | {metrics['recall_at_k']:.4f} | "
            f"{metrics['mrr']:.4f} | {metrics['ndcg_at_k']:.4f} | "
            f"{metrics['latency_ms']['mean']:.1f} | "
            f"{metrics['latency_ms']['p95']:.1f} | "
            f"{metrics['fallback_rate'] * 100:.1f}% |"
        )

    no_gold = sum(
        1 for question in report["questions"] if not question["expected_doc_ids"]
    )
    if no_gold:
        lines.extend(
            [
                "",
                f"> Note: {no_gold} question(s) have no expected documents "
                "(e.g. high-level or info-not-found prompts) and therefore "
                "score 0.0 under the retrieval metric definitions.",
            ]
        )

    generation = report.get("generation")
    if generation:
        mean_scores = generation["mean_scores"]
        lines.extend(
            [
                "",
                "## Generation Evaluation",
                "",
                f"Strategy: `{generation['strategy']}` | "
                f"Model: `{generation['model']}` | "
                f"Scored: {generation['questions_scored']}/"
                f"{generation['questions_evaluated']}",
                "",
                "| Metric | Mean Score (1-5) |",
                "| --- | ---: |",
                f"| Faithfulness | {mean_scores['faithfulness']:.2f} |",
                f"| Answer Relevance | "
                f"{mean_scores['answer_relevance']:.2f} |",
                f"| Citation Accuracy | "
                f"{mean_scores['citation_accuracy']:.2f} |",
            ]
        )

    return "\n".join(lines) + "\n"


class Command(BaseCommand):
    help = (
        "Benchmark vector/keyword/hybrid/hybrid_rerank retrieval against a "
        "JSONL question set and optionally judge generated answers."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--questions",
            default="reduced_corpus/questions.jsonl",
            help=(
                "Path to the JSONL question set "
                "(default: reduced_corpus/questions.jsonl)."
            ),
        )
        parser.add_argument(
            "--strategies",
            default=",".join(services.STRATEGIES),
            help=(
                "Comma-separated retrieval strategies "
                f"(default: {','.join(services.STRATEGIES)})."
            ),
        )
        parser.add_argument(
            "--top-k",
            type=int,
            default=services.DEFAULT_TOP_K,
            help=f"Evaluation cut-off K (default: {services.DEFAULT_TOP_K}).",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help="Maximum number of questions to evaluate (default: all).",
        )
        parser.add_argument(
            "--eval-generation",
            action="store_true",
            help=(
                "Also generate answers with hybrid_rerank and score them with "
                "the LLM-as-a-Judge evaluator."
            ),
        )
        parser.add_argument(
            "--gen-limit",
            type=int,
            default=20,
            help="Maximum questions for generation evaluation (default: 20).",
        )
        parser.add_argument(
            "--output-dir",
            default="eval_results",
            help="Directory for benchmark.json and benchmark.md "
            "(default: eval_results).",
        )
        parser.add_argument(
            "--request-interval",
            type=float,
            default=1.0,
            help=(
                "Minimum seconds between embedding/rerank provider requests "
                "to avoid rate limits (default: 1.0; 0 disables pacing)."
            ),
        )

    def handle(self, *args, **options):
        questions_path = _resolve_path(options["questions"])
        output_dir = _resolve_path(options["output_dir"])

        top_k = options["top_k"]
        if not 1 <= top_k <= services.MAX_TOP_K:
            raise CommandError(
                f"--top-k must be between 1 and {services.MAX_TOP_K}"
            )
        limit = options["limit"]
        if limit is not None and limit < 1:
            raise CommandError("--limit must be positive")
        eval_generation = options["eval_generation"]
        gen_limit = options["gen_limit"]
        if eval_generation and gen_limit < 1:
            raise CommandError("--gen-limit must be positive")
        strategies = _parse_strategies(options["strategies"])
        request_interval = options["request_interval"]
        if request_interval < 0:
            raise CommandError("--request-interval must be non-negative")
        questions = load_questions(questions_path, limit)

        coverage = _ground_truth_coverage(questions)
        missing = coverage["missing_document_ids"]
        if missing:
            self.stderr.write(
                f"Warning: {len(missing)} gold document ID(s) are not indexed "
                f"(showing up to 5): {missing[:5]}"
            )

        pacer = RequestPacer(request_interval)
        needs_embeddings = (
            bool(set(strategies) & EMBEDDING_STRATEGIES) or eval_generation
        )
        embedding_provider = (
            CachedEmbeddingProvider(
                services.get_embedding_provider(), pacer=pacer
            )
            if needs_embeddings
            else None
        )
        retrying_reranker: RetryingReranker | None = None
        reranker = None
        if services.STRATEGY_HYBRID_RERANK in strategies or eval_generation:
            retrying_reranker = RetryingReranker(
                get_reranker(
                    api_key=settings.RERANK_API_KEY,
                    base_url=settings.RERANK_BASE_URL,
                    model=settings.RERANK_MODEL,
                    timeout=settings.RERANK_TIMEOUT_SECONDS,
                ),
                pacer=pacer,
            )
            reranker = CachedReranker(retrying_reranker)
        llm_provider = _default_llm_provider() if eval_generation else None

        question_rows: list[dict[str, Any]] = []
        total = len(questions)
        for position, question in enumerate(questions, start=1):
            strategy_rows = {
                strategy: _score_retrieval(
                    strategy,
                    question,
                    top_k=top_k,
                    embedding_provider=embedding_provider,
                    reranker=reranker,
                )
                for strategy in strategies
            }
            question_rows.append(
                {
                    "question_id": question.question_id,
                    "question": question.text,
                    "expected_doc_ids": sorted(question.expected_doc_ids),
                    "strategies": strategy_rows,
                }
            )
            if position % 25 == 0 or position == total:
                self.stdout.write(
                    f"Evaluated {position}/{total} questions"
                )

        summary = {
            strategy: _summarize_strategy(
                [row["strategies"][strategy] for row in question_rows]
            )
            for strategy in strategies
        }

        generation = None
        if eval_generation:
            generation = self._run_generation_eval(
                questions[:gen_limit],
                top_k=top_k,
                embedding_provider=embedding_provider,
                reranker=reranker,
                llm_provider=llm_provider,
            )

        report = {
            "config": {
                "generated_at": datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "questions_file": str(questions_path),
                "output_dir": str(output_dir),
                "questions_evaluated": total,
                "top_k": top_k,
                "strategies": strategies,
                "limit": limit,
                "ground_truth_coverage": coverage,
                "models": {
                    "embedding": (
                        settings.OPENAI_EMBEDDING_MODEL
                        if needs_embeddings
                        else None
                    ),
                    "rerank": settings.RERANK_MODEL if reranker else None,
                    "llm": settings.DEEPSEEK_MODEL if eval_generation else None,
                },
                "provider_pacing": {
                    "request_interval_seconds": request_interval,
                },
                "reranker_rate_limit_retries": {
                    "count": (
                        len(retrying_reranker.retry_events)
                        if retrying_reranker
                        else 0
                    ),
                    "events": (
                        retrying_reranker.retry_events
                        if retrying_reranker
                        else []
                    ),
                },
                "generation_eval": {
                    "enabled": eval_generation,
                    "strategy": (
                        services.STRATEGY_HYBRID_RERANK
                        if eval_generation
                        else None
                    ),
                    "gen_limit": gen_limit if eval_generation else None,
                },
            },
            "summary": summary,
            "generation": generation,
            "questions": question_rows,
        }

        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "benchmark.json"
        markdown_path = output_dir / "benchmark.md"
        json_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        markdown_path.write_text(_render_markdown(report), encoding="utf-8")

        self.stdout.write("")
        self.stdout.write(_format_summary_table(summary, strategies, top_k))
        if generation:
            scores = generation["mean_scores"]
            self.stdout.write("")
            self.stdout.write(
                "Generation eval (hybrid_rerank): "
                f"faithfulness={scores['faithfulness']:.2f} "
                f"answer_relevance={scores['answer_relevance']:.2f} "
                f"citation_accuracy={scores['citation_accuracy']:.2f} "
                f"({generation['questions_scored']}/"
                f"{generation['questions_evaluated']} scored)"
            )
        self.stdout.write("")
        self.stdout.write(f"Wrote JSON report: {json_path}")
        self.stdout.write(f"Wrote Markdown report: {markdown_path}")

    def _run_generation_eval(
        self,
        questions: list[EvalQuestion],
        *,
        top_k: int,
        embedding_provider: CachedEmbeddingProvider | None,
        reranker: BaseReranker | None,
        llm_provider: BaseLLMProvider | None,
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        total = len(questions)
        for position, question in enumerate(questions, start=1):
            row: dict[str, Any] = {
                "question_id": question.question_id,
                "question": question.text,
                "expected_doc_ids": sorted(question.expected_doc_ids),
            }
            try:
                ask = services.answer_question(
                    question.text,
                    strategy=services.STRATEGY_HYBRID_RERANK,
                    top_k=top_k,
                    embedding_provider=embedding_provider,
                    reranker=reranker,
                    llm_provider=llm_provider,
                )
                citations = [
                    {
                        "citation_index": citation.citation_index,
                        "external_id": citation.external_id,
                        "source_type": citation.source_type,
                        "title": citation.title,
                        "score": citation.score,
                    }
                    for citation in ask.citations
                ]
                judge = evaluate_answer(
                    question.text,
                    ask.answer,
                    [hit.content for hit in ask.sources],
                    citations,
                    llm_provider,
                )
            except (JudgeError, LLMError) as exc:
                self.stderr.write(
                    f"Generation eval failed for {question.question_id}: {exc}"
                )
                row["error"] = str(exc)
                rows.append(row)
            else:
                row.update(
                    {
                        "answer": ask.answer,
                        "citations": citations,
                        "judge": asdict(judge),
                        "fallback_used": ask.fallback_used,
                        "model": ask.model,
                        "prompt_tokens": ask.prompt_tokens,
                        "completion_tokens": ask.completion_tokens,
                        "total_tokens": ask.total_tokens,
                        "retrieval_latency_ms": ask.retrieval_latency_ms,
                        "llm_latency_ms": ask.llm_latency_ms,
                        "total_latency_ms": ask.total_latency_ms,
                    }
                )
                rows.append(row)
            if position % 10 == 0 or position == total:
                self.stdout.write(
                    f"Generation eval {position}/{total}"
                )

        scored = [row for row in rows if "judge" in row]
        return {
            "enabled": True,
            "strategy": services.STRATEGY_HYBRID_RERANK,
            "model": settings.DEEPSEEK_MODEL,
            "questions_evaluated": len(rows),
            "questions_scored": len(scored),
            "mean_scores": _judge_mean_scores(rows),
            "latency_ms": compute_latency_stats(
                [row["total_latency_ms"] for row in scored]
            ),
            "questions": rows,
        }
