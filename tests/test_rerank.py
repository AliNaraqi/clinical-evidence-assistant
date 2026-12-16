"""Tests for cross-encoder reranking, with the model stubbed out.

The scoring model is replaced by a keyword counter so the ordering logic can be
tested without a 400 MB download or a GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval.rerank import CrossEncoderReranker  # noqa: E402


class _StubReranker(CrossEncoderReranker):
    """Scores a pair by how many query words appear in the document."""

    def __init__(self):
        super().__init__()
        self.pairs_scored = 0

    def score_pairs(self, queries, documents, batch_size=16):  # type: ignore[override]
        if len(queries) != len(documents):
            raise ValueError("length mismatch")
        self.pairs_scored += len(queries)
        scores = [
            float(sum(1 for word in q.lower().split() if word in d.lower()))
            for q, d in zip(queries, documents)
        ]
        return np.asarray(scores, dtype="float32")


DOCS = {
    "a": "metformin cardiovascular mortality trial",
    "b": "semaglutide weight loss",
    "c": "lace plant leaves",
    "d": "metformin mortality",
}


def test_rerank_reorders_by_score():
    rr = _StubReranker()
    out = rr.rerank(["metformin mortality"], [["c", "b", "a"]], DOCS, depth=3)
    assert out.doc_ids[0][0] == "a", "best-scoring candidate must move to rank 1"
    assert out.scores[0] == sorted(out.scores[0], reverse=True)


def test_candidates_beyond_depth_are_appended_not_dropped():
    rr = _StubReranker()
    out = rr.rerank(["metformin mortality"], [["c", "b", "a", "d"]], DOCS, depth=2)
    # Only c and b are rescored; a and d keep first-stage order behind them.
    assert out.doc_ids[0][-2:] == ["a", "d"]
    assert set(out.doc_ids[0]) == {"a", "b", "c", "d"}, "reranking must not lose recall"
    assert rr.pairs_scored == 2, "only the head should cost forward passes"


def test_rerank_scores_exactly_queries_times_depth_pairs():
    rr = _StubReranker()
    rr.rerank(["q1", "q2", "q3"], [["a", "b", "c"]] * 3, DOCS, depth=2)
    assert rr.pairs_scored == 6


def test_missing_document_text_scores_as_empty_rather_than_raising():
    rr = _StubReranker()
    out = rr.rerank(["metformin"], [["a", "missing-id"]], DOCS, depth=2)
    assert out.doc_ids[0][0] == "a"
    assert "missing-id" in out.doc_ids[0]


def test_tail_scores_sort_below_every_reranked_document():
    rr = _StubReranker()
    out = rr.rerank(["metformin mortality"], [["c", "a", "d"]], DOCS, depth=2)
    head_scores = out.scores[0][:2]
    assert out.scores[0][-1] == float("-inf")
    assert all(s > float("-inf") for s in head_scores)


def test_ties_keep_first_stage_order():
    rr = _StubReranker()
    # 'b' and 'c' both score 0 for this query; stable sort preserves input order.
    out = rr.rerank(["metformin"], [["b", "c"]], DOCS, depth=2)
    assert out.doc_ids[0] == ["b", "c"]


def test_score_pairs_rejects_length_mismatch():
    with pytest.raises(ValueError):
        _StubReranker().score_pairs(["q"], ["d1", "d2"])


def test_empty_query_list_is_handled():
    out = _StubReranker().rerank([], [], DOCS, depth=5)
    assert out.doc_ids == [] and out.scores == []
