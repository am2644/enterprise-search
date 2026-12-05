import pytest

from apps.search.services import reciprocal_rank_fusion


def test_single_list_preserves_order_with_expected_scores():
    fused = reciprocal_rank_fusion([[10, 20, 30]], k=60)

    assert [item_id for item_id, _ in fused] == [10, 20, 30]
    assert fused[0][1] == pytest.approx(1 / 61)
    assert fused[1][1] == pytest.approx(1 / 62)
    assert fused[2][1] == pytest.approx(1 / 63)


def test_overlapping_items_accumulate_scores():
    fused = reciprocal_rank_fusion([[1, 2], [2, 3]], k=60)
    scores = dict(fused)

    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[1] == pytest.approx(1 / 61)
    assert scores[3] == pytest.approx(1 / 62)
    # Overlap boost lifts the shared item above both single-list items.
    assert [item_id for item_id, _ in fused] == [2, 1, 3]


def test_identical_scores_are_tie_broken_by_item_id():
    fused = reciprocal_rank_fusion([[7], [5]], k=60)

    assert fused[0][1] == pytest.approx(fused[1][1])
    assert [item_id for item_id, _ in fused] == [5, 7]


def test_mirrored_rankings_produce_equal_top_scores():
    fused = reciprocal_rank_fusion([[1, 2], [2, 1]], k=60)
    scores = dict(fused)

    assert scores[1] == pytest.approx(scores[2])
    assert [item_id for item_id, _ in fused] == [1, 2]


def test_k_shrinks_scores_as_it_grows():
    small_k = dict(reciprocal_rank_fusion([[1], [2]], k=1))
    large_k = dict(reciprocal_rank_fusion([[1], [2]], k=1000))

    assert small_k[1] == pytest.approx(0.5)
    assert large_k[1] == pytest.approx(1 / 1001)
    assert large_k[1] < small_k[1]


def test_empty_lists_return_empty():
    assert reciprocal_rank_fusion([], k=60) == []
    assert reciprocal_rank_fusion([[], []], k=60) == []


def test_negative_k_is_rejected():
    with pytest.raises(ValueError, match="k must be non-negative"):
        reciprocal_rank_fusion([[1]], k=-1)
