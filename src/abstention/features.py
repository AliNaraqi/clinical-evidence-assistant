"""Features for the abstention gate (plan section 3.6).

All of these are computed from the *retrieval score profile* alone -- no model
call, so the gate can decide whether to answer before paying for generation.
The intuition each one encodes:

``top1``
    Absolute best match. Low means nothing in the index looks relevant.
``top1_minus_top2`` / ``top1_minus_top5`` / ``top1_minus_mean``
    Margin. A single clearly-best document looks different from ten
    indistinguishable mediocre ones, even when ``top1`` is identical.
``n_within_90pct`` / ``n_within_75pct``
    How many documents are competitive with the best. A broad plateau of
    near-ties is the signature of a query the index cannot resolve.
``score_std`` / ``score_range``
    Spread of the whole head.

**``depth_available`` is deliberately NOT a feature.** It was one, and it leaked
the label outright: the unanswerable condition is *built* by removing documents,
so candidate depth is 100 for answerable rows and ~68 for unanswerable ones. On
its own it scored AUROC 0.999, and the full feature set scored a perfect 1.0000
-- a number that measures the construction of the benchmark, not the gate. At
inference time nothing tells you documents were removed; you simply get a
ranked list. With it dropped the same model scores 0.856, which is the honest
figure. It is still computed and carried alongside the features as a
*diagnostic* column so the removal stays auditable.

Scores are left on their native scale (BM25 sums vs cosine) deliberately: a gate
is trained per retriever, so cross-retriever comparability is not needed, and
normalising would discard the absolute-magnitude signal ``top1`` provides.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "top1",
    "top1_minus_top2",
    "top1_minus_top5",
    "top1_minus_mean",
    "mean_top5",
    "score_std",
    "score_range",
    "n_within_90pct",
    "n_within_75pct",
]

# Computed and reported, never trained on. See the module docstring.
DIAGNOSTIC_NAMES = ["depth_available"]


def _at(scores: np.ndarray, index: int) -> float:
    return float(scores[index]) if len(scores) > index else 0.0


def score_features(scores: Sequence[float], depth_available: int | None = None) -> dict[str, float]:
    """Feature dict for one query's ranked score list."""
    array = np.asarray([float(s) for s in scores], dtype=float)
    if array.size == 0:
        return {name: 0.0 for name in FEATURE_NAMES + DIAGNOSTIC_NAMES}

    top1 = float(array[0])
    # Relative thresholds, so the same definition works for BM25 sums and for
    # cosines in [-1, 1]. Guarded against a non-positive top score.
    scale = abs(top1) if abs(top1) > 1e-9 else 1.0

    features = {
        "top1": top1,
        "top1_minus_top2": top1 - _at(array, 1),
        "top1_minus_top5": top1 - _at(array, 4),
        "top1_minus_mean": top1 - float(array.mean()),
        "mean_top5": float(array[:5].mean()),
        "score_std": float(array.std()),
        "score_range": top1 - float(array.min()),
        "n_within_90pct": float(np.sum(array >= top1 - 0.10 * scale)),
        "n_within_75pct": float(np.sum(array >= top1 - 0.25 * scale)),
        "depth_available": float(depth_available if depth_available is not None else array.size),
    }
    return features


def build_feature_frame(examples: pd.DataFrame) -> pd.DataFrame:
    """Featurise an answerable/unanswerable example table."""
    rows = [
        score_features(record.scores, depth_available=getattr(record, "depth_available", None))
        for record in examples.itertuples()
    ]
    frame = pd.DataFrame(rows, columns=FEATURE_NAMES + DIAGNOSTIC_NAMES)
    frame["pubid"] = examples["pubid"].values
    frame["condition"] = examples["condition"].values
    frame["label"] = examples["label"].values
    return frame
