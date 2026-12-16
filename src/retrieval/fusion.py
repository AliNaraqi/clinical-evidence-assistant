"""Combine ranked lists from several retrievers (plan section 3.4).

Reciprocal rank fusion is the default because it needs no score calibration.
BM25 scores are unbounded sums of term weights; cosine similarities live in
[-1, 1]. Normalising those onto a common scale requires per-query statistics
that shift with the query, and getting it wrong quietly favours whichever
retriever has the wider spread. RRF throws the scores away and keeps only the
ranks::

    score(d) = sum over retrievers of 1 / (k + rank_r(d))

``k`` (60 by convention, Cormack et al. 2009) damps the top ranks so a single
retriever's confident first place cannot dominate agreement further down.

``normalised_score_fusion`` is kept alongside it for the ablation, so the
README can show what score fusion costs rather than just asserting RRF is
better.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_K = 60


def reciprocal_rank_fusion(
    runs: Mapping[str, Sequence[Sequence[str]]],
    k: int = DEFAULT_K,
    top_k: int = 100,
    weights: Mapping[str, float] | None = None,
) -> list[list[str]]:
    """Fuse per-query ranked doc_id lists from several retrievers.

    ``runs`` maps a retriever name to its ranked lists, one per query, all of
    the same length. Returns the fused ranking per query.
    """
    if not runs:
        raise ValueError("no runs to fuse")
    lengths = {name: len(rows) for name, rows in runs.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"runs cover different query counts: {lengths}")

    n_queries = next(iter(lengths.values()))
    weights = weights or {name: 1.0 for name in runs}
    fused: list[list[str]] = []

    for i in range(n_queries):
        scores: dict[str, float] = defaultdict(float)
        for name, rows in runs.items():
            weight = weights.get(name, 1.0)
            for rank, doc_id in enumerate(rows[i], start=1):
                scores[doc_id] += weight / (k + rank)
        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        fused.append([doc_id for doc_id, _ in ordered[:top_k]])
    return fused


def _min_max(scores: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(scores)), float(np.max(scores))
    if hi - lo < 1e-12:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def normalised_score_fusion(
    runs: Mapping[str, Sequence[Sequence[str]]],
    scores: Mapping[str, Sequence[Sequence[float]]],
    top_k: int = 100,
    weights: Mapping[str, float] | None = None,
) -> list[list[str]]:
    """Min-max normalise each retriever's scores per query, then sum.

    Included for comparison only -- see the module docstring on why this is the
    fragile option. A document missing from one retriever's list contributes 0
    from that retriever, which is itself an assumption RRF does not need.
    """
    weights = weights or {name: 1.0 for name in runs}
    n_queries = len(next(iter(runs.values())))
    fused: list[list[str]] = []

    for i in range(n_queries):
        combined: dict[str, float] = defaultdict(float)
        for name, rows in runs.items():
            row_scores = np.asarray(scores[name][i], dtype=float)
            if len(row_scores) == 0:
                continue
            for doc_id, score in zip(rows[i], _min_max(row_scores)):
                combined[doc_id] += weights.get(name, 1.0) * float(score)
        ordered = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0]))
        fused.append([doc_id for doc_id, _ in ordered[:top_k]])
    return fused
