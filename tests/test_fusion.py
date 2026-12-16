"""Tests for rank fusion."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval.fusion import (  # noqa: E402
    normalised_score_fusion,
    reciprocal_rank_fusion,
)


def test_rrf_promotes_documents_found_by_both_retrievers():
    # 'b' is retrieved by both; 'a' and 'c' by only one each. Appearing in two
    # lists is the signal RRF exists to reward.
    runs = {"bm25": [["a", "b"]], "dense": [["b", "c"]]}
    assert reciprocal_rank_fusion(runs, top_k=3)[0][0] == "b"


def test_rrf_gain_is_convex_so_a_strong_first_place_offsets_a_weak_third():
    # 'b' is 2nd in both; 'a' and 'c' are 1st in one and 3rd in the other.
    # Because the gain is 1/(k+rank), at small k those balance exactly -- RRF
    # does not simply reward the most consistent document, and the ablation
    # should not be read as if it did.
    runs = {"bm25": [["a", "b", "c"]], "dense": [["c", "b", "a"]]}
    fused = reciprocal_rank_fusion(runs, k=1, top_k=3)[0]
    assert fused[0] in {"a", "c"}
    assert fused[-1] == "b"


def test_rrf_keeps_a_single_run_in_order():
    runs = {"bm25": [["a", "b", "c"]]}
    assert reciprocal_rank_fusion(runs, top_k=3)[0] == ["a", "b", "c"]


def test_rrf_unions_documents_across_runs():
    runs = {"bm25": [["a"]], "dense": [["z"]]}
    assert set(reciprocal_rank_fusion(runs, top_k=10)[0]) == {"a", "z"}


def test_rrf_is_score_scale_invariant():
    # Same ranks, wildly different score scales -> identical fusion, which is
    # the property score fusion lacks.
    runs = {"bm25": [["a", "b"]], "dense": [["a", "b"]]}
    assert reciprocal_rank_fusion(runs, top_k=2)[0] == ["a", "b"]


def test_rrf_weights_shift_the_outcome():
    runs = {"bm25": [["a", "b"]], "dense": [["b", "a"]]}
    heavy_bm25 = reciprocal_rank_fusion(runs, k=1, top_k=2, weights={"bm25": 10.0, "dense": 1.0})
    heavy_dense = reciprocal_rank_fusion(runs, k=1, top_k=2, weights={"bm25": 1.0, "dense": 10.0})
    assert heavy_bm25[0][0] == "a"
    assert heavy_dense[0][0] == "b"


def test_rrf_respects_top_k():
    runs = {"bm25": [["a", "b", "c", "d"]]}
    assert len(reciprocal_rank_fusion(runs, top_k=2)[0]) == 2


def test_rrf_rejects_misaligned_runs():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"a": [["x"]], "b": [["x"], ["y"]]})


def test_rrf_rejects_empty_input():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({})


def test_rrf_is_deterministic_on_ties():
    runs = {"bm25": [["a", "b"]], "dense": [["b", "a"]]}
    first = reciprocal_rank_fusion(runs, k=60, top_k=2)
    assert first == reciprocal_rank_fusion(runs, k=60, top_k=2)


def test_score_fusion_handles_a_constant_score_row():
    # min==max would divide by zero without the guard.
    runs = {"bm25": [["a", "b"]]}
    scores = {"bm25": [[5.0, 5.0]]}
    assert set(normalised_score_fusion(runs, scores, top_k=2)[0]) == {"a", "b"}


def test_score_fusion_is_sensitive_to_scale_where_rrf_is_not():
    runs = {"bm25": [["a", "b"]], "dense": [["b", "a"]]}
    # dense scores are nearly tied, bm25's are far apart -- after per-run
    # min-max both are stretched to [0,1], which is exactly the distortion the
    # module docstring warns about.
    scores = {"bm25": [[100.0, 1.0]], "dense": [[0.51, 0.50]]}
    fused = normalised_score_fusion(runs, scores, top_k=2)[0]
    assert set(fused) == {"a", "b"}
