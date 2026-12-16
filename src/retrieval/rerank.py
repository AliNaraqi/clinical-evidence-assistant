"""Cross-encoder reranking of the top candidates (plan section 3.4).

A bi-encoder scores a query and a document independently, so it never sees the
two together. A cross-encoder concatenates them into one input and attends
across both, which is why it reranks well and why it cannot be used for first-
stage search: every (query, document) pair needs its own forward pass. Hence
"rerank top 50 only".

Cost is the thing to keep in view. 1,000 queries x 50 candidates is 50,000
forward passes over ~512 tokens -- *more* compute than encoding the whole
39,461-document index once, and it has to be repeated for every first-stage
configuration in the ablation. On four CPU cores that is hours per row, so
``src.retrieval.gpu_export`` ships candidates to a free GPU the same way it
ships documents.

``ncbi/MedCPT-Cross-Encoder`` is the in-domain choice (trained on PubMed click
logs alongside the MedCPT bi-encoders); ``BAAI/bge-reranker-base`` is the
general-domain comparison.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np

log = logging.getLogger(__name__)

MEDCPT_CROSS = "ncbi/MedCPT-Cross-Encoder"
BGE_RERANKER = "BAAI/bge-reranker-base"


@dataclass
class RerankResult:
    doc_ids: list[list[str]]
    scores: list[list[float]]


class CrossEncoderReranker:
    """Score (query, document) pairs with a sequence-classification head."""

    def __init__(
        self,
        model_name: str = MEDCPT_CROSS,
        max_length: int = 512,
        threads: int | None = None,
        device: str | None = None,
    ) -> None:
        import torch

        torch.set_num_threads(threads or os.cpu_count() or 4)
        self.model_name = model_name
        self.max_length = max_length
        self.name = "medcpt-cross" if model_name == MEDCPT_CROSS else "bge-reranker"
        self._torch = torch
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tok = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(self.model_name)
            .to(self._device)
            .eval()
        )
        log.info("loaded %s on %s", self.model_name, self._device)

    def score_pairs(
        self, queries: Sequence[str], documents: Sequence[str], batch_size: int = 16
    ) -> np.ndarray:
        """Relevance logit for each (query, document) pair, in input order."""
        if len(queries) != len(documents):
            raise ValueError(f"{len(queries)} queries vs {len(documents)} documents")
        if not queries:
            return np.zeros(0, dtype="float32")
        self._load()

        out: list[np.ndarray] = []
        total = len(queries)
        for start in range(0, total, batch_size):
            encoded = self._tok(
                list(queries[start : start + batch_size]),
                list(documents[start : start + batch_size]),
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self._device)
            with self._torch.no_grad():
                logits = self._model(**encoded).logits
            # MedCPT's cross-encoder emits a single relevance logit; BGE's
            # reranker-base does too. A 2-logit head would need softmax, so
            # take the last column rather than assuming shape (n, 1).
            scores = logits[:, -1] if logits.ndim == 2 else logits.reshape(-1)
            out.append(scores.float().cpu().numpy())
            if (start // batch_size) % 20 == 0:
                log.info("  reranked %d/%d pairs", min(start + batch_size, total), total)
        return np.concatenate(out).astype("float32")

    def rerank(
        self,
        queries: Sequence[str],
        candidate_ids: Sequence[Sequence[str]],
        doc_text: dict[str, str],
        depth: int = 50,
        batch_size: int = 16,
    ) -> RerankResult:
        """Rerank each query's top ``depth`` candidates.

        Candidates beyond ``depth`` keep their first-stage order *below* every
        reranked document, so Recall@100 can only improve or stay flat -- the
        reranker is never allowed to discard recall the first stage earned.
        """
        flat_queries: list[str] = []
        flat_docs: list[str] = []
        spans: list[tuple[int, int]] = []
        for query, candidates in zip(queries, candidate_ids):
            head = list(candidates)[:depth]
            start = len(flat_queries)
            for doc_id in head:
                flat_queries.append(query)
                flat_docs.append(doc_text.get(doc_id, ""))
            spans.append((start, len(flat_queries)))

        log.info(
            "reranking %d pairs (%d queries x top %d) with %s",
            len(flat_queries), len(queries), depth, self.name,
        )
        all_scores = self.score_pairs(flat_queries, flat_docs, batch_size=batch_size)

        ranked_ids: list[list[str]] = []
        ranked_scores: list[list[float]] = []
        for (start, end), candidates in zip(spans, candidate_ids):
            head = list(candidates)[:depth]
            tail = list(candidates)[depth:]
            chunk = all_scores[start:end]
            order = np.argsort(-chunk, kind="stable")
            ids = [head[i] for i in order] + tail
            scores = [float(chunk[i]) for i in order] + [float("-inf")] * len(tail)
            ranked_ids.append(ids)
            ranked_scores.append(scores)
        return RerankResult(doc_ids=ranked_ids, scores=ranked_scores)
