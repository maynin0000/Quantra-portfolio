import math

import pytest

from rag_lab.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank, rrf_fuse


def test_recall_at_k_hits_only_within_k():
    ranked = ["a", "b", "c", "d", "e", "f"]
    assert recall_at_k(ranked, {"f"}, 5) == 0.0
    assert recall_at_k(ranked, {"e"}, 5) == 1.0
    assert recall_at_k(ranked, set(), 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a", "b"], {"a"}) == 0.5
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0
    assert reciprocal_rank(["a"] + ["x"] * 20, {"a"}, k=10) == 1.0


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, 5) == pytest.approx(1.0)
    partial = ndcg_at_k(["x", "a"], {"a"}, 5)
    assert partial == pytest.approx(1 / math.log2(3))


def test_percentile_matches_linear_interpolation():
    xs = [10, 20, 30, 40, 50]
    assert percentile(xs, 50) == 30
    assert percentile(xs, 95) == pytest.approx(48.0)
    assert math.isnan(percentile([], 95))


def test_rrf_prefers_documents_ranked_high_by_both():
    dense = ["a", "b", "c"]
    bm25 = ["c", "a", "d"]
    fused = rrf_fuse([dense, bm25], k=60)
    assert fused[0] == "a"  # 1등 + 2등
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_weights_shift_order():
    fused = rrf_fuse([["a", "b"], ["b", "a"]], k=1, weights=[1.0, 3.0])
    assert fused[0] == "b"
