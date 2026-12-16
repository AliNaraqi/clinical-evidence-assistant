"""Retrieval metrics for the PubMedQA evaluation.

One caveat shapes everything here: **each question has exactly one gold
document** (its source article). With a single relevant document per query,

* ``Recall@k`` equals Hit@k -- the fraction of questions whose gold abstract
  appears in the top k. It is reported as Recall@k to match the plan, but it is
  a hit rate, not a graded recall over many relevant documents.
* ``nDCG@k`` reduces to ``1 / log2(rank + 1)`` averaged over questions, since
  the ideal DCG is 1. It is still worth reporting next to Recall@k because it
  is rank-sensitive: a retriever that puts the gold document first and one that
  buries it at rank 10 have the same Recall@10 but very different nDCG@10.
* ``MRR`` is reported for the same reason and over the full retrieved depth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


@dataclass
class RetrievalMetrics:
    n_queries: int
    recall_at: dict[int, float] = field(default_factory=dict)
    ndcg_at: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    median_rank: float = float("nan")
    not_found: int = 0

    def as_row(self) -> dict[str, float | int]:
        row: dict[str, float | int] = {"n_queries": self.n_queries}
        for k in sorted(self.recall_at):
            row[f"recall@{k}"] = round(self.recall_at[k], 4)
        for k in sorted(self.ndcg_at):
            row[f"ndcg@{k}"] = round(self.ndcg_at[k], 4)
        row["mrr"] = round(self.mrr, 4)
        row["median_rank"] = self.median_rank
        row["not_found"] = self.not_found
        return row


def gold_ranks(
    retrieved: Sequence[Sequence[str]], gold_ids: Sequence[str]
) -> list[int | None]:
    """1-based rank of each query's gold document, or None if not retrieved."""
    if len(retrieved) != len(gold_ids):
        raise ValueError(
            f"{len(retrieved)} result rows for {len(gold_ids)} queries"
        )
    ranks: list[int | None] = []
    for row, gold in zip(retrieved, gold_ids):
        rank: int | None = None
        for position, doc_id in enumerate(row, start=1):
            if doc_id == gold:
                rank = position
                break
        ranks.append(rank)
    return ranks


def evaluate(
    retrieved: Sequence[Sequence[str]],
    gold_ids: Sequence[str],
    ks: Iterable[int] = (1, 5, 10, 20, 50, 100),
) -> RetrievalMetrics:
    """Score a run. ``retrieved[i]`` is query i's ranked doc_ids."""
    ranks = gold_ranks(retrieved, gold_ids)
    n = len(ranks)
    found = [r for r in ranks if r is not None]

    metrics = RetrievalMetrics(n_queries=n, not_found=n - len(found))
    for k in ks:
        hits = [r for r in found if r <= k]
        metrics.recall_at[k] = len(hits) / n if n else 0.0
        # Single relevant document => ideal DCG is 1, so nDCG is just the gain.
        metrics.ndcg_at[k] = sum(1.0 / math.log2(r + 1) for r in hits) / n if n else 0.0
    metrics.mrr = sum(1.0 / r for r in found) / n if n else 0.0
    metrics.median_rank = float(np.median(found)) if found else float("nan")
    return metrics


def bootstrap_ci(
    retrieved: Sequence[Sequence[str]],
    gold_ids: Sequence[str],
    k: int = 10,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% CI for Recall@k by bootstrapping over queries.

    With 1,000 questions a difference of a point or two between configurations
    is inside the noise; the ablation table needs this to say so honestly.
    """
    ranks = gold_ranks(retrieved, gold_ids)
    hits = np.array([1.0 if (r is not None and r <= k) else 0.0 for r in ranks])
    rng = np.random.default_rng(seed)
    n = len(hits)
    if n == 0:
        return (float("nan"), float("nan"))
    means = hits[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))
