"""The full answer pipeline: retrieve -> gate -> generate -> verify.

This is the object the demo and the end-to-end evaluation both drive, so the
ordering decisions live here rather than being re-made in each caller.

Why the gate runs *before* generation: the abstention features are computed
from the retrieval score profile alone, so a question the gate rejects costs no
LLM call at all. On CPU that is the difference between a 2-second abstention
and a 150-second one, and it is also the honest ordering -- if the evidence is
not there, generating first and suppressing afterwards just invites the model
to produce something quotable.

The verifier runs *after* generation because it needs the generated sentences.
Its verdicts do not silently rewrite the answer: unsupported sentences are
reported alongside it, since hiding them would make the citation-precision
metric unmeasurable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.abstention.features import FEATURE_NAMES, score_features
from src.generation.answer import Answer, answer_question, sources_from_docs
from src.generation.prompts import ABSTAIN_TOKEN

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    question: str
    answered: bool
    answer_text: str
    abstain_reason: str | None = None
    p_answerable: float | None = None
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    answer: Answer | None = None
    verification: list[dict[str, Any]] = field(default_factory=list)
    citation_precision: float | None = None
    seconds: float = 0.0


class EvidencePipeline:
    """Retrieval + optional gate + generation + optional verification."""

    def __init__(
        self,
        retriever,
        doc_lookup: dict[str, dict[str, str]],
        llm=None,
        gate=None,
        verifier=None,
        top_k: int = 8,
        drop_invalid_citations: bool = True,
        collection_name: str | None = None,
    ) -> None:
        self.retriever = retriever
        self.doc_lookup = doc_lookup
        self.llm = llm
        self.collection_name = collection_name
        # A gate is fitted to one index's score scale. Using it on another
        # makes every question look unanswerable, which reads as a cautious
        # system rather than a broken one -- so refuse it outright.
        if (
            gate is not None
            and collection_name is not None
            and getattr(gate, "trained_on", None) not in (None, collection_name)
        ):
            log.error(
                "abstention gate was fitted on the %r index but this pipeline queries "
                "%r; BM25 scores are not comparable across indexes, so the gate is "
                "disabled. Refit it on %r or run the demo with --collection %s.",
                gate.trained_on, collection_name, collection_name, gate.trained_on,
            )
            gate = None
        self.gate = gate
        self.verifier = verifier
        self.top_k = top_k
        self.drop_invalid_citations = drop_invalid_citations

    def retrieve(self, question: str) -> tuple[list[str], list[float]]:
        ids, scores = self.retriever.search([question], top_k=max(self.top_k, 10))
        return [str(d) for d in ids[0]], [float(s) for s in scores[0]]

    def _gate_probability(self, scores: list[float]) -> float | None:
        if self.gate is None:
            return None
        features = pd.DataFrame([score_features(scores, depth_available=len(scores))])
        return float(self.gate.predict_proba(features[FEATURE_NAMES])[0])

    def answer(self, question: str) -> PipelineResult:
        import time

        started = time.time()
        doc_ids, scores = self.retrieve(question)
        retrieved = [
            {
                "doc_id": doc_id,
                "score": score,
                "title": self.doc_lookup.get(doc_id, {}).get("title", ""),
            }
            for doc_id, score in zip(doc_ids[: self.top_k], scores[: self.top_k])
        ]

        result = PipelineResult(
            question=question, answered=False, answer_text="", retrieved=retrieved
        )

        if not doc_ids:
            result.answer_text = ABSTAIN_TOKEN
            result.abstain_reason = "nothing was retrieved for this question"
            result.seconds = time.time() - started
            return result

        probability = self._gate_probability(scores)
        result.p_answerable = probability
        if (
            probability is not None
            and self.gate is not None
            and probability < getattr(self.gate, "threshold", 0.5)
        ):
            result.answer_text = ABSTAIN_TOKEN
            result.abstain_reason = (
                f"the abstention gate scored this {probability:.2f}, below its "
                f"{getattr(self.gate, 'threshold', 0.5):.2f} threshold -- the "
                "retrieved evidence does not look strong enough to answer from"
            )
            result.seconds = time.time() - started
            return result

        if self.llm is None:
            result.abstain_reason = "no language model is configured"
            result.answer_text = ABSTAIN_TOKEN
            result.seconds = time.time() - started
            return result

        sources = sources_from_docs(doc_ids[: self.top_k], self.doc_lookup)
        generated = answer_question(
            self.llm, question, sources, drop_invalid_citations=self.drop_invalid_citations
        )
        result.answer = generated
        result.answer_text = generated.text
        result.answered = not generated.abstained
        if generated.abstained:
            result.abstain_reason = "the model judged the sources insufficient"

        if self.verifier is not None and generated.sentences:
            verdict = self.verifier.verify_answer(generated.sentences, {
                doc_id: self.doc_lookup.get(doc_id, {}).get("text", "")
                for doc_id in generated.cited_doc_ids
            })
            result.verification = [
                {
                    "sentence": v.sentence,
                    "label": v.label,
                    "entailment": round(v.entailment_score, 3),
                    "citations": v.citations,
                }
                for v in verdict.verdicts
            ]
            result.citation_precision = verdict.citation_precision

        result.seconds = time.time() - started
        return result
