import math

import pytest

from core_ai.eval_metrics import (
    average_metrics,
    compute_latency_stats,
    deduplicate_doc_ids,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestDeduplicateDocIds:
    def test_preserves_first_occurrence_order(self):
        assert deduplicate_doc_ids(["a", "b", "a", "c", "b"]) == [
            "a",
            "b",
            "c",
        ]

    def test_empty_input(self):
        assert deduplicate_doc_ids([]) == []

    def test_all_unique_input_is_unchanged(self):
        assert deduplicate_doc_ids(["x", "y", "z"]) == ["x", "y", "z"]


class TestRecallAtK:
    def test_full_recall(self):
        assert (
            recall_at_k(
                ["x", "a", "y", "c"], {"a", "c"}, 4
            )
            == 1.0
        )

    def test_partial_recall_with_cutoff(self):
        assert recall_at_k(["x", "a", "y", "c"], {"a", "c"}, 2) == 0.5

    def test_no_hits(self):
        assert recall_at_k(["x", "y", "z"], {"a", "c"}, 3) == 0.0

    def test_empty_expected_set_returns_zero(self):
        assert recall_at_k(["a", "b"], set(), 5) == 0.0

    def test_zero_or_negative_k_returns_zero(self):
        assert recall_at_k(["a"], {"a"}, 0) == 0.0
        assert recall_at_k(["a"], {"a"}, -1) == 0.0

    def test_k_larger_than_ranking(self):
        assert recall_at_k(["a"], {"a", "b"}, 10) == 0.5

    def test_duplicate_retrieved_ids_do_not_inflate(self):
        assert recall_at_k(["a", "a", "a"], {"a", "b"}, 3) == 0.5


class TestReciprocalRank:
    def test_first_relevant_at_rank_two(self):
        assert reciprocal_rank(["x", "a"], {"a"}, 5) == 0.5

    def test_first_relevant_at_rank_one(self):
        assert reciprocal_rank(["a", "x"], {"a"}, 5) == 1.0

    def test_no_relevant_document(self):
        assert reciprocal_rank(["x", "y"], {"a"}, 5) == 0.0

    def test_relevant_document_beyond_cutoff(self):
        assert reciprocal_rank(["x", "a"], {"a"}, 1) == 0.0

    def test_duplicate_irrelevant_ids_shift_the_rank(self):
        assert reciprocal_rank(["x", "x", "a"], {"a"}, 5) == pytest.approx(
            1 / 3
        )

    def test_duplicate_relevant_ids_keep_first_rank(self):
        assert reciprocal_rank(["a", "a"], {"a"}, 5) == 1.0

    def test_empty_expected_set_returns_zero(self):
        assert reciprocal_rank(["a"], set(), 5) == 0.0


class TestNdcgAtK:
    def test_exact_value_with_hit_at_rank_three(self):
        # DCG  = 1/log2(2) + 1/log2(4) = 1.5
        # IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.6309297535714574
        expected = 1.5 / (1.0 + 1.0 / math.log2(3))
        assert ndcg_at_k(["a", "x", "b"], {"a", "b"}, 3) == pytest.approx(
            expected
        )

    def test_single_hit_at_rank_two(self):
        assert ndcg_at_k(["x", "a"], {"a"}, 2) == pytest.approx(
            1.0 / math.log2(3)
        )

    def test_perfect_ranking_is_one(self):
        assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)

    def test_no_hits_returns_zero(self):
        assert ndcg_at_k(["x", "y", "z"], {"a"}, 3) == 0.0

    def test_hit_beyond_cutoff_returns_zero(self):
        assert ndcg_at_k(["x", "a"], {"a"}, 1) == 0.0

    def test_empty_expected_set_returns_zero(self):
        assert ndcg_at_k(["a", "b"], set(), 5) == 0.0

    def test_zero_k_returns_zero(self):
        assert ndcg_at_k(["a"], {"a"}, 0) == 0.0

    def test_idcg_is_truncated_to_k(self):
        # With three gold docs but k=1, a single hit at rank 1 is perfect.
        assert ndcg_at_k(["a"], {"a", "b", "c"}, 1) == 1.0

    def test_duplicate_relevant_ids_cannot_exceed_one(self):
        assert ndcg_at_k(["a", "a"], {"a"}, 2) == 1.0


class TestComputeLatencyStats:
    def test_even_sample_linear_interpolation(self):
        stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0])
        assert stats["mean"] == 25.0
        assert stats["p50"] == 25.0
        assert stats["p95"] == pytest.approx(38.5)

    def test_input_order_does_not_matter(self):
        ordered = compute_latency_stats([10.0, 20.0, 30.0, 40.0])
        shuffled = compute_latency_stats([40.0, 10.0, 30.0, 20.0])
        assert ordered == shuffled

    def test_single_value(self):
        assert compute_latency_stats([42.0]) == {
            "mean": 42.0,
            "p50": 42.0,
            "p95": 42.0,
        }

    def test_two_values(self):
        stats = compute_latency_stats([5.0, 10.0])
        assert stats["mean"] == 7.5
        assert stats["p50"] == 7.5
        assert stats["p95"] == pytest.approx(9.75)

    def test_empty_input_returns_zeros(self):
        assert compute_latency_stats([]) == {
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
        }


class TestAverageMetrics:
    def test_averages_each_requested_key(self):
        rows = [
            {"recall_at_k": 1.0, "mrr": 1.0},
            {"recall_at_k": 0.0, "mrr": 0.5},
            {"recall_at_k": 0.5, "mrr": 0.25},
        ]
        result = average_metrics(rows, ["recall_at_k", "mrr"])
        assert result["recall_at_k"] == pytest.approx(0.5)
        assert result["mrr"] == pytest.approx(0.5833333333333333)

    def test_empty_rows_return_zeros(self):
        assert average_metrics([], ["recall_at_k", "mrr"]) == {
            "recall_at_k": 0.0,
            "mrr": 0.0,
        }

    def test_missing_key_raises(self):
        with pytest.raises(KeyError):
            average_metrics([{"recall_at_k": 1.0}], ["mrr"])
