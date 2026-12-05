"""Retrieval engine for hybrid RAG search.

Strategies:
- ``vector``: pgvector cosine-distance nearest neighbours.
- ``keyword``: PostgreSQL full-text search (websearch syntax + ts_rank).
- ``hybrid``: Reciprocal Rank Fusion of the vector and keyword rankings.
- ``hybrid_rerank``: RRF candidates reordered by the AvalAI reranker,
  degrading gracefully to the RRF order if the reranker is unavailable.

Every orchestrated ``search`` call writes a ``SearchLog`` row, including
failed searches (status ``error``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

from django.conf import settings
from django.contrib.postgres.search import SearchQuery, SearchRank
from django.db.models import F
from pgvector.django import CosineDistance

from apps.documents.models import Document, DocumentChunk
from apps.search.models import SearchLog
from core_ai.embeddings import BaseEmbeddingProvider, get_embedding_provider
from core_ai.llm import BaseLLMProvider, get_llm_provider
from core_ai.prompts import (
    PromptContextChunk,
    build_rag_messages,
    extract_citation_indices,
)
from core_ai.reranker import (
    BaseReranker,
    RerankerHTTPError,
    RerankerNetworkError,
    RerankerResponseError,
    RerankerTimeoutError,
    get_reranker,
)

logger = logging.getLogger(__name__)

STRATEGY_VECTOR = "vector"
STRATEGY_KEYWORD = "keyword"
STRATEGY_HYBRID = "hybrid"
STRATEGY_HYBRID_RERANK = "hybrid_rerank"
STRATEGIES = (
    STRATEGY_VECTOR,
    STRATEGY_KEYWORD,
    STRATEGY_HYBRID,
    STRATEGY_HYBRID_RERANK,
)
DEFAULT_STRATEGY = STRATEGY_HYBRID_RERANK

DEFAULT_TOP_K = 5
MAX_TOP_K = 50
CANDIDATE_MULTIPLIER = 4
MIN_CANDIDATE_LIMIT = 20
DEFAULT_RERANK_CANDIDATES = 20

NO_CONTEXT_ANSWER = (
    "No relevant documents were found in the indexed corpus, so there is "
    "not enough context to answer this question."
)

# PostgreSQL ts_rank returns float4 epsilon (~1e-20) instead of exact 0 for
# multi-term queries with no matching lexemes, so "rank > 0" alone would leak
# non-matches. Anything below this is noise.
MIN_KEYWORD_RANK = 1e-9

# Reranker failures that degrade to RRF order instead of failing the search.
# 4xx responses are configuration errors and propagate.
_DEGRADABLE_RERANK_ERRORS = (
    RerankerTimeoutError,
    RerankerNetworkError,
    RerankerResponseError,
)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: int
    external_id: str
    source_type: str
    title: str
    content: str
    score: float
    rank: int


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    strategy: str
    results: list[RetrievedChunk]
    latency_ms: int
    fallback_used: bool = False


@dataclass(frozen=True)
class Citation:
    citation_index: int
    chunk_id: int
    document_id: int
    external_id: str
    source_type: str
    title: str
    score: float


@dataclass(frozen=True)
class AskResult:
    query: str
    answer: str
    strategy: str
    model: str
    fallback_used: bool
    citations: list[Citation]
    sources: list[RetrievedChunk]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    retrieval_latency_ms: int
    llm_latency_ms: int
    total_latency_ms: int


def _elapsed_ms(start: float) -> int:
    return max(0, round((time.perf_counter() - start) * 1000))


def _validate_strategy(strategy: str) -> str:
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy {strategy!r}; expected one of {', '.join(STRATEGIES)}"
        )
    return strategy


def _validate_top_k(top_k: int) -> int:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
    return top_k


def _validate_source_types(
    source_types: Sequence[str] | None,
) -> list[str] | None:
    if not source_types:
        return None
    invalid = sorted(set(source_types) - set(Document.SourceType.values))
    if invalid:
        raise ValueError(f"Invalid source_types: {invalid}")
    return list(source_types)


def _base_chunks(
    source_types: Sequence[str] | None = None,
):
    """Chunks whose parent document finished ingestion, optionally filtered."""
    chunks = DocumentChunk.objects.filter(
        document__ingestion_status=Document.IngestionStatus.COMPLETED,
    ).select_related("document")
    if source_types:
        chunks = chunks.filter(document__source_type__in=source_types)
    return chunks


def _to_hit(chunk: DocumentChunk, *, score: float, rank: int) -> RetrievedChunk:
    document = chunk.document
    return RetrievedChunk(
        chunk_id=chunk.pk,
        document_id=document.pk,
        external_id=document.external_id,
        source_type=document.source_type,
        title=document.title,
        content=chunk.content,
        score=score,
        rank=rank,
    )


def vector_search(
    query: str,
    *,
    top_k: int,
    source_types: Sequence[str] | None = None,
    embedding_provider: BaseEmbeddingProvider | None = None,
) -> list[RetrievedChunk]:
    provider = embedding_provider or get_embedding_provider()
    query_vector = provider.embed_query(query)
    chunks = (
        _base_chunks(source_types)
        .filter(embedding__isnull=False)
        .annotate(distance=CosineDistance("embedding", query_vector))
        .order_by("distance", "pk")[:top_k]
    )
    return [
        _to_hit(chunk, score=1.0 - float(chunk.distance), rank=rank)
        for rank, chunk in enumerate(chunks, start=1)
    ]


def keyword_search(
    query: str,
    *,
    top_k: int,
    source_types: Sequence[str] | None = None,
) -> list[RetrievedChunk]:
    search_query = SearchQuery(query, config="english", search_type="websearch")
    chunks = (
        _base_chunks(source_types)
        .filter(search_vector__isnull=False)
        # F() keeps ts_rank on the stored tsvector; a bare string makes Django
        # wrap the column in to_tsvector(), which re-tokenizes the tsvector text
        # and destroys term positions.
        .annotate(rank_score=SearchRank(F("search_vector"), search_query))
        .filter(rank_score__gt=MIN_KEYWORD_RANK)
        .order_by("-rank_score", "pk")[:top_k]
    )
    return [
        _to_hit(chunk, score=float(chunk.rank_score), rank=rank)
        for rank, chunk in enumerate(chunks, start=1)
    ]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[int]], *, k: int = 60
) -> list[tuple[int, float]]:
    """Fuse ranked ID lists: ``score = sum(1 / (k + rank))``, 1-based ranks.

    Items appearing in several lists accumulate score (overlap boost).
    Ties are broken by item ID so output is deterministic.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _fuse_hit_lists(
    hit_lists: Sequence[list[RetrievedChunk]], *, top_k: int
) -> list[RetrievedChunk]:
    by_id: dict[int, RetrievedChunk] = {}
    for hits in hit_lists:
        for hit in hits:
            by_id.setdefault(hit.chunk_id, hit)
    fused = reciprocal_rank_fusion(
        [[hit.chunk_id for hit in hits] for hits in hit_lists],
        k=settings.RRF_K,
    )
    return [
        replace(by_id[chunk_id], score=score, rank=rank)
        for rank, (chunk_id, score) in enumerate(fused[:top_k], start=1)
    ]


def hybrid_search(
    query: str,
    *,
    top_k: int,
    source_types: Sequence[str] | None = None,
    candidate_limit: int | None = None,
    embedding_provider: BaseEmbeddingProvider | None = None,
) -> list[RetrievedChunk]:
    if candidate_limit is None:
        candidate_limit = max(top_k * CANDIDATE_MULTIPLIER, MIN_CANDIDATE_LIMIT)
    vector_hits = vector_search(
        query,
        top_k=candidate_limit,
        source_types=source_types,
        embedding_provider=embedding_provider,
    )
    keyword_hits = keyword_search(
        query, top_k=candidate_limit, source_types=source_types
    )
    return _fuse_hit_lists([vector_hits, keyword_hits], top_k=top_k)


def _default_reranker() -> BaseReranker:
    return get_reranker(
        api_key=settings.RERANK_API_KEY,
        base_url=settings.RERANK_BASE_URL,
        model=settings.RERANK_MODEL,
        timeout=settings.RERANK_TIMEOUT_SECONDS,
    )


def hybrid_rerank_search(
    query: str,
    *,
    top_k: int,
    source_types: Sequence[str] | None = None,
    rerank_candidates: int | None = None,
    embedding_provider: BaseEmbeddingProvider | None = None,
    reranker: BaseReranker | None = None,
) -> tuple[list[RetrievedChunk], bool]:
    """Return ``(results, fallback_used)``.

    Timeouts, network failures, malformed responses, and HTTP 5xx from the
    reranker degrade to the RRF-ordered candidates. Other errors (e.g. 4xx
    auth/config problems) propagate so they are not silently masked.
    """
    rerank_candidates = rerank_candidates or DEFAULT_RERANK_CANDIDATES
    candidates = hybrid_search(
        query,
        top_k=max(rerank_candidates, top_k),
        source_types=source_types,
        embedding_provider=embedding_provider,
    )
    if not candidates:
        return [], False

    reranker = reranker or _default_reranker()
    try:
        reranked = reranker.rerank(
            query,
            [candidate.content for candidate in candidates],
            top_n=min(top_k, len(candidates)),
        )
    except _DEGRADABLE_RERANK_ERRORS as exc:
        logger.warning(
            "Reranking failed (%s); falling back to RRF order", exc
        )
        return candidates[:top_k], True
    except RerankerHTTPError as exc:
        if not exc.is_server_error:
            raise
        logger.warning(
            "Reranking failed with HTTP %s; falling back to RRF order",
            exc.status_code,
        )
        return candidates[:top_k], True

    results: list[RetrievedChunk] = []
    for item in reranked:
        if not 0 <= item.index < len(candidates):
            continue
        results.append(
            replace(
                candidates[item.index],
                score=item.relevance_score,
                rank=len(results) + 1,
            )
        )
    return results[:top_k], False


def _run_strategy(
    strategy: str,
    query: str,
    *,
    top_k: int,
    source_types: Sequence[str] | None,
    embedding_provider: BaseEmbeddingProvider | None,
    reranker: BaseReranker | None,
) -> tuple[list[RetrievedChunk], bool]:
    if strategy == STRATEGY_VECTOR:
        return (
            vector_search(
                query,
                top_k=top_k,
                source_types=source_types,
                embedding_provider=embedding_provider,
            ),
            False,
        )
    if strategy == STRATEGY_KEYWORD:
        return keyword_search(query, top_k=top_k, source_types=source_types), False
    if strategy == STRATEGY_HYBRID:
        return (
            hybrid_search(
                query,
                top_k=top_k,
                source_types=source_types,
                embedding_provider=embedding_provider,
            ),
            False,
        )
    return hybrid_rerank_search(
        query,
        top_k=top_k,
        source_types=source_types,
        embedding_provider=embedding_provider,
        reranker=reranker,
    )


def search(
    *,
    query: str,
    strategy: str = DEFAULT_STRATEGY,
    top_k: int = DEFAULT_TOP_K,
    source_types: Sequence[str] | None = None,
    embedding_provider: BaseEmbeddingProvider | None = None,
    reranker: BaseReranker | None = None,
) -> RetrievalResult:
    """Run a search and persist a ``SearchLog`` for the request."""
    query = (query or "").strip()
    if not query:
        raise ValueError("query must not be empty")
    strategy = _validate_strategy(strategy)
    top_k = _validate_top_k(top_k)
    source_types = _validate_source_types(source_types)
    filters = {"source_types": list(source_types)} if source_types else {}

    start = time.perf_counter()
    try:
        results, fallback_used = _run_strategy(
            strategy,
            query,
            top_k=top_k,
            source_types=source_types,
            embedding_provider=embedding_provider,
            reranker=reranker,
        )
    except Exception:
        SearchLog.objects.create(
            query=query,
            strategy=strategy,
            status=SearchLog.Status.ERROR,
            results_count=0,
            latency_ms=_elapsed_ms(start),
            filters=filters,
            retrieved_chunk_ids=[],
        )
        raise

    latency_ms = _elapsed_ms(start)
    SearchLog.objects.create(
        query=query,
        strategy=strategy,
        status=(
            SearchLog.Status.DEGRADED
            if fallback_used
            else SearchLog.Status.SUCCESS
        ),
        results_count=len(results),
        latency_ms=latency_ms,
        filters=filters,
        retrieved_chunk_ids=[result.chunk_id for result in results],
    )
    return RetrievalResult(
        query=query,
        strategy=strategy,
        results=results,
        latency_ms=latency_ms,
        fallback_used=fallback_used,
    )


def _default_llm_provider() -> BaseLLMProvider:
    return get_llm_provider(
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=settings.DEEPSEEK_BASE_URL,
        model=settings.DEEPSEEK_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        timeout=settings.LLM_TIMEOUT_SECONDS,
    )


def answer_question(
    query: str,
    strategy: str = DEFAULT_STRATEGY,
    top_k: int = DEFAULT_TOP_K,
    source_types: list[str] | None = None,
    *,
    embedding_provider: BaseEmbeddingProvider | None = None,
    reranker: BaseReranker | None = None,
    llm_provider: BaseLLMProvider | None = None,
) -> AskResult:
    """Retrieve context, generate a grounded answer, and map citations.

    If retrieval returns no chunks the LLM is not called; a grounded
    no-context answer is returned with empty citations and zero usage.
    """
    start = time.perf_counter()
    retrieval = search(
        query=query,
        strategy=strategy,
        top_k=top_k,
        source_types=source_types,
        embedding_provider=embedding_provider,
        reranker=reranker,
    )

    if not retrieval.results:
        total_latency_ms = _elapsed_ms(start)
        logger.info(
            "ask: no retrieval results (strategy=%s, retrieval_ms=%d)",
            retrieval.strategy,
            retrieval.latency_ms,
        )
        return AskResult(
            query=retrieval.query,
            answer=NO_CONTEXT_ANSWER,
            strategy=retrieval.strategy,
            model=settings.DEEPSEEK_MODEL,
            fallback_used=retrieval.fallback_used,
            citations=[],
            sources=[],
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            retrieval_latency_ms=retrieval.latency_ms,
            llm_latency_ms=0,
            total_latency_ms=total_latency_ms,
        )

    prompt_chunks = [
        PromptContextChunk(
            index=rank,
            source_type=hit.source_type,
            title=hit.title,
            content=hit.content,
        )
        for rank, hit in enumerate(retrieval.results, start=1)
    ]
    messages = build_rag_messages(retrieval.query, prompt_chunks)
    provider = llm_provider or _default_llm_provider()
    llm_response = provider.generate(messages)

    citations = []
    for index in extract_citation_indices(
        llm_response.content, len(retrieval.results)
    ):
        hit = retrieval.results[index - 1]
        citations.append(
            Citation(
                citation_index=index,
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                external_id=hit.external_id,
                source_type=hit.source_type,
                title=hit.title,
                score=hit.score,
            )
        )

    llm_latency_ms = max(0, round(llm_response.latency_ms))
    total_latency_ms = _elapsed_ms(start)
    logger.info(
        "ask: strategy=%s sources=%d citations=%d prompt_tokens=%d "
        "completion_tokens=%d total_tokens=%d retrieval_ms=%d "
        "llm_ms=%d total_ms=%d",
        retrieval.strategy,
        len(retrieval.results),
        len(citations),
        llm_response.prompt_tokens,
        llm_response.completion_tokens,
        llm_response.total_tokens,
        retrieval.latency_ms,
        llm_latency_ms,
        total_latency_ms,
    )

    return AskResult(
        query=retrieval.query,
        answer=llm_response.content,
        strategy=retrieval.strategy,
        model=llm_response.model,
        fallback_used=retrieval.fallback_used,
        citations=citations,
        sources=retrieval.results,
        prompt_tokens=llm_response.prompt_tokens,
        completion_tokens=llm_response.completion_tokens,
        total_tokens=llm_response.total_tokens,
        retrieval_latency_ms=retrieval.latency_ms,
        llm_latency_ms=llm_latency_ms,
        total_latency_ms=total_latency_ms,
    )
