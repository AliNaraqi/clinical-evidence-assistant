"""Tests for the NLI citation verifier, with the MNLI model stubbed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.verify.nli import (  # noqa: E402
    CONTRADICTION,
    ENTAILMENT,
    NEUTRAL,
    AnswerVerdict,
    NLIVerifier,
    SentenceVerdict,
    split_windows,
)


class _StubVerifier(NLIVerifier):
    """Keyword-driven stand-in for an MNLI checkpoint."""

    def __init__(self, label_order=("contradiction", "neutral", "entailment")):
        super().__init__()
        self._label_order = list(label_order)
        self._model = object()  # satisfies the _load() guard
        self.pairs_scored = 0

    def _load(self):  # type: ignore[override]
        return None

    def score_pairs(self, premises, hypotheses, batch_size=8):  # type: ignore[override]
        if len(premises) != len(hypotheses):
            raise ValueError("length mismatch")
        self.pairs_scored += len(premises)
        rows = []
        for premise, hypothesis in zip(premises, hypotheses):
            if "noninferior" in hypothesis and "noninferior" in premise:
                probs = {"entailment": 0.9, "neutral": 0.08, "contradiction": 0.02}
            elif "inferior" in hypothesis and "noninferior" in premise:
                probs = {"entailment": 0.05, "neutral": 0.15, "contradiction": 0.80}
            else:
                probs = {"entailment": 0.1, "neutral": 0.85, "contradiction": 0.05}
            rows.append([probs[label] for label in self._label_order])
        return np.asarray(rows, dtype="float32")


PREMISE = "Oral semaglutide was noninferior to placebo. The trial enrolled 3183 patients."
DOCS = {"31185157": PREMISE}


# --- windowing --------------------------------------------------------------
def test_short_text_is_one_window():
    assert split_windows("One. Two.") == ["One. Two."]


def test_long_text_is_split_into_overlapping_windows():
    text = " ".join(f"Sentence {i}." for i in range(10))
    windows = split_windows(text, window_sentences=3, stride=2)
    assert len(windows) > 1
    assert all(w.count(".") <= 3 for w in windows)
    # Overlap means consecutive windows share a sentence.
    assert windows[0].split(". ")[-1].strip(".") in windows[1]


def test_empty_text_yields_no_windows():
    assert split_windows("   ") == []


def test_last_sentence_always_appears_in_some_window():
    # Regression: range(0, n - window + 1, stride) drops the tail whenever the
    # sentence count is not stride-aligned. For a 4-sentence structured
    # abstract that removed CONCLUSIONS -- the sentence claims come from --
    # and the verifier scored a clearly supported claim at 0.05 instead of 0.99.
    for n in range(4, 12):
        text = " ".join(f"S{i}." for i in range(1, n + 1))
        windows = split_windows(text, window_sentences=3, stride=2)
        assert f"S{n}." in " ".join(windows), f"tail lost for {n} sentences"


def test_whole_source_is_scored_alongside_windows():
    verifier = _StubViewer = _StubVerifier()
    verifier.verify_sentence("Oral semaglutide was noninferior to placebo.", DOCS)
    # Premise set = full text + windows, so a short source is scored at least once.
    assert verifier.pairs_scored >= 1


def test_citation_markers_are_stripped_from_the_hypothesis():
    from src.verify.nli import strip_citations

    assert strip_citations("A claim [PMID:123].") == "A claim ."
    assert strip_citations("A claim [HCPM:00082460#7] and more [PMID: 9].") == "A claim  and more ."
    assert strip_citations("No markers here.") == "No markers here."


# --- sentence verdicts ------------------------------------------------------
def test_supported_claim_is_entailed():
    verdict = _StubVerifier().verify_sentence(
        "Oral semaglutide was noninferior to placebo.", DOCS
    )
    assert verdict.label == ENTAILMENT and verdict.supported


def test_unsupported_claim_is_neutral_not_contradiction():
    # The common real failure: plausible clinical padding the source never makes.
    verdict = _StubVerifier().verify_sentence(
        "Oral semaglutide reduced all-cause mortality.", DOCS
    )
    assert verdict.label == NEUTRAL and not verdict.supported


def test_opposite_claim_is_contradicted():
    verdict = _StubVerifier().verify_sentence(
        "Oral semaglutide was inferior to placebo.", DOCS
    )
    assert verdict.label == CONTRADICTION and not verdict.supported


def test_sentence_with_no_resolvable_citation_is_unsupported():
    verdict = _StubVerifier().verify_sentence("A claim with nothing behind it.", {})
    assert verdict.label == NEUTRAL and verdict.citations == []


def test_any_citation_entailing_is_enough():
    docs = {"irrelevant": "Something else entirely.", "31185157": PREMISE}
    verdict = _StubVerifier().verify_sentence(
        "Oral semaglutide was noninferior to placebo.", docs
    )
    assert verdict.supported
    assert verdict.per_citation["31185157"] > verdict.per_citation["irrelevant"]


def test_label_order_is_read_from_the_model_not_assumed():
    # A checkpoint with the reverse label order must still work.
    reversed_stub = _StubVerifier(label_order=("entailment", "neutral", "contradiction"))
    verdict = reversed_stub.verify_sentence("Oral semaglutide was noninferior to placebo.", DOCS)
    assert verdict.label == ENTAILMENT


def test_score_pairs_rejects_length_mismatch():
    with pytest.raises(ValueError):
        _StubVerifier().score_pairs(["a"], ["b", "c"])


# --- answer-level aggregation ----------------------------------------------
def test_answer_verdict_counts_and_precision():
    verifier = _StubVerifier()
    answer = verifier.verify_answer(
        [
            {"text": "Oral semaglutide was noninferior to placebo.", "citations": ["31185157"]},
            {"text": "Oral semaglutide reduced all-cause mortality.", "citations": ["31185157"]},
            {"text": "Oral semaglutide was inferior to placebo.", "citations": ["31185157"]},
        ],
        DOCS,
    )
    assert answer.n_sentences == 3
    assert answer.n_supported == 1
    assert answer.n_contradicted == 1
    assert answer.citation_precision == pytest.approx(1 / 3)


def test_empty_answer_metrics_are_nan_not_zero():
    import math

    answer = AnswerVerdict(verdicts=[])
    assert math.isnan(answer.citation_precision)
    assert math.isnan(answer.mean_entailment)


def test_citations_missing_from_the_collection_are_skipped():
    verifier = _StubVerifier()
    answer = verifier.verify_answer(
        [{"text": "Some claim.", "citations": ["not-in-index"]}], DOCS
    )
    assert answer.verdicts[0].citations == []


def test_verdict_dataclass_supported_property():
    assert SentenceVerdict("s", ["1"], ENTAILMENT, 0.9).supported
    assert not SentenceVerdict("s", ["1"], NEUTRAL, 0.2).supported
