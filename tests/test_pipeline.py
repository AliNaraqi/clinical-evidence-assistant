"""Tests for the end-to-end pipeline wiring."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.llm import EchoLLM  # noqa: E402
from src.generation.prompts import ABSTAIN_TOKEN  # noqa: E402
from src.pipeline import EvidencePipeline  # noqa: E402

LOOKUP = {
    "1": {"title": "Metformin and mortality", "text": "Metformin reduced mortality in adults."},
    "2": {"title": "Other", "text": "Unrelated content."},
}


class _StubRetriever:
    def __init__(self, ids=("1", "2"), scores=(20.0, 10.0)):
        self._ids, self._scores = list(ids), list(scores)

    def search(self, queries, top_k=100):
        return (
            np.array([self._ids] * len(queries), dtype=object),
            np.array([self._scores] * len(queries), dtype=float),
        )


class _StubGate:
    def __init__(self, probability: float, threshold: float = 0.5, trained_on=None):
        self.probability = probability
        self.threshold = threshold
        self.trained_on = trained_on

    def predict_proba(self, X):
        return np.full(len(X), self.probability)


def test_pipeline_answers_when_the_gate_is_confident():
    pipeline = EvidencePipeline(
        _StubRetriever(),
        LOOKUP,
        llm=EchoLLM("Metformin reduced mortality [PMID:1]."),
        gate=_StubGate(0.9),
    )
    result = pipeline.answer("Does metformin reduce mortality?")
    assert result.answered
    assert "[PMID:1]" in result.answer_text
    assert result.p_answerable == 0.9


def test_pipeline_abstains_without_calling_the_model():
    llm = EchoLLM("should never be used")
    pipeline = EvidencePipeline(_StubRetriever(), LOOKUP, llm=llm, gate=_StubGate(0.1))
    result = pipeline.answer("Does metformin reduce mortality?")
    assert not result.answered
    assert result.answer_text == ABSTAIN_TOKEN
    assert llm.calls == [], "gating before generation must save the LLM call"
    assert "below its" in (result.abstain_reason or "")


def test_pipeline_abstains_when_nothing_is_retrieved():
    pipeline = EvidencePipeline(
        _StubRetriever(ids=[], scores=[]), LOOKUP, llm=EchoLLM("x"), gate=None
    )
    result = pipeline.answer("anything")
    assert result.answer_text == ABSTAIN_TOKEN
    assert "nothing was retrieved" in (result.abstain_reason or "")


def test_mismatched_gate_is_refused_not_applied():
    # A gate fitted to the eval index would abstain on everything here.
    gate = _StubGate(0.1, trained_on="eval")
    pipeline = EvidencePipeline(
        _StubRetriever(), LOOKUP, llm=EchoLLM("Claim [PMID:1]."),
        gate=gate, collection_name="app",
    )
    assert pipeline.gate is None
    assert pipeline.answer("q").answered, "with the bad gate dropped the answer proceeds"


def test_matching_gate_is_kept():
    gate = _StubGate(0.9, trained_on="eval")
    pipeline = EvidencePipeline(
        _StubRetriever(), LOOKUP, llm=EchoLLM("Claim [PMID:1]."),
        gate=gate, collection_name="eval",
    )
    assert pipeline.gate is gate


def test_gate_without_provenance_is_allowed_anywhere():
    pipeline = EvidencePipeline(
        _StubRetriever(), LOOKUP, llm=EchoLLM("Claim [PMID:1]."),
        gate=_StubGate(0.9), collection_name="app",
    )
    assert pipeline.gate is not None


def test_no_llm_configured_yields_an_explicit_abstention():
    pipeline = EvidencePipeline(_StubRetriever(), LOOKUP, llm=None, gate=None)
    result = pipeline.answer("q")
    assert result.answer_text == ABSTAIN_TOKEN
    assert "no language model" in (result.abstain_reason or "")


def test_retrieved_evidence_is_reported_with_scores():
    pipeline = EvidencePipeline(_StubRetriever(), LOOKUP, llm=EchoLLM("Claim [PMID:1]."), top_k=2)
    result = pipeline.answer("q")
    assert [r["doc_id"] for r in result.retrieved] == ["1", "2"]
    assert result.retrieved[0]["score"] == 20.0
    assert result.retrieved[0]["title"] == "Metformin and mortality"
