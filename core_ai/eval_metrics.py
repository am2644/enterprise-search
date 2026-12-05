"""Retrieval evaluation metrics.

Pure Python: this module never imports Django.

Conventions
-----------
- A ranking is a list of document IDs ordered best-first.
- Ranks are 1-indexed, and ``k`` is the evaluation cut-off.
- ``expected_doc_ids`` are the gold/relevant document IDs.
- Retrieval returns *chunks*, so callers evaluating at document level must
  first map chunks to ``Document.external_id`` and call
  :func:`deduplicate_doc_ids` to collapse repeated documents while preserving
  the rank of each document's best chunk.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def deduplicate_doc_ids(retrieved_doc_ids: Sequence[str]) -> list[str]:
    """Return doc IDs in first-occurrence order, dropping later repeats.

    ``["a", "b", "a", "c", "b"] -> ["a", "b", "c"]``. Document-level metrics
    should use this so several chunks from the same document occupy only the
    rank of that document's highest-ranked chunk.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc_id)
    return unique


def recall_at_k(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Iterable[str],
    k: int,
) -> float:
    """Fraction of gold documents found in the top ``k`` results.

    ``|unique(top_k) ∩ expected| / |expected|``. Returns ``0.0`` when
    ``expected_doc_ids`` is empty (nothing to recall) or ``k <= 0``.
    Duplicate retrieved IDs cannot inflate the score.
    """
    expected = set(expected_doc_ids)
    if not expected or k <= 0:
        return 0.0
    top_k = set(retrieved_doc_ids[:k])
    return len(top_k & expected) / len(expected)


def reciprocal_rank(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Iterable[str],
    k: int,
) -> float:
    """Reciprocal rank of the first relevant document within the top ``k``.

    Returns ``1 / rank`` for the first relevant hit (1-indexed), or ``0.0``
    when there is no hit, ``k <= 0``, or no gold documents are given.
    """
    expected = set(expected_doc_ids)
    if not expected or k <= 0:
        return 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_doc_ids: Sequence[str],
    expected_doc_ids: Iterable[str],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at ``k`` with binary relevance.

    ``DCG@k = sum(1 / log2(rank + 1))`` over relevant hits, and
    ``IDCG@k = sum(1 / log2(rank + 1))`` for the ideal ranking
    (``min(k, |expected|)`` hits). Returns ``DCG / IDCG`` in ``[0, 1]``, or
    ``0.0`` when there are no gold documents, ``k <= 0``, or no hits.

    Repeated IDs contribute only at their first occurrence so a duplicated
    relevant document cannot push the score above 1.0.
    """
    expected = set(expected_doc_ids)
    if not expected or k <= 0:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        if doc_id in expected:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(k, len(expected))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def _percentile(ordered: Sequence[float], fraction: float) -> float:
    """Linear-interpolation percentile over an already sorted sequence."""
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def compute_latency_stats(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Return ``mean``, ``p50`` and ``p95`` of the given latencies.

    Percentiles use linear interpolation between order statistics (the same
    convention as NumPy's default). An empty input yields all-zero stats.
    """
    if not latencies_ms:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    ordered = sorted(float(value) for value in latencies_ms)
    return {
        "mean": sum(ordered) / len(ordered),
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
    }


def average_metrics(
    metric_rows: Iterable[Mapping[str, float]],
    metric_keys: Sequence[str],
) -> dict[str, float]:
    """Arithmetic mean of each requested metric across per-question rows.

    Returns ``0.0`` for every metric when there are no rows. Missing keys
    raise ``KeyError`` rather than being silently scored as zero.
    """
    rows = list(metric_rows)
    if not rows:
        return {key: 0.0 for key in metric_keys}
    count = len(rows)
    return {
        key: sum(float(row[key]) for row in rows) / count for key in metric_keys
    }
