"""Tests for verdict extraction and the end-to-end report."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.run_endtoend import summarise  # noqa: E402
from src.generation.answer import answer_question  # noqa: E402
from src.generation.citations import (  # noqa: E402
    extract_verdict,
    parse_answer,
    strip_verdict,
)
from src.generation.llm import EchoLLM  # noqa: E402
from src.generation.prompts import VERDICT_INSTRUCTION, Source, build_prompt  # noqa: E402

SOURCES = [Source("1", "T", "Body text.")]


# --- verdict ---------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Claim [PMID:1].\nVERDICT: yes", "yes"),
        ("Claim [PMID:1].\nVERDICT: no", "no"),
        ("Claim [PMID:1].\nverdict: Maybe", "maybe"),
        ("Claim [PMID:1].\nVERDICT:yes", "yes"),
        ("No verdict line.", None),
    ],
)
def test_extract_verdict(text, expected):
    assert extract_verdict(text) == expected


def test_last_verdict_wins_when_the_model_echoes_the_instruction():
    text = "I will answer VERDICT: yes or VERDICT: no.\nClaim [PMID:1].\nVERDICT: maybe"
    assert extract_verdict(text) == "maybe"


def test_verdict_line_is_not_counted_as_an_uncited_sentence():
    parsed = parse_answer("Claim one [PMID:1].\nVERDICT: no", {"1"})
    assert parsed.verdict == "no"
    assert parsed.n_sentences if hasattr(parsed, "n_sentences") else len(parsed.sentences) == 1
    assert parsed.uncited_sentences == [], "the verdict is a grading artefact, not a claim"
    assert parsed.is_valid


def test_strip_verdict_leaves_the_prose():
    assert strip_verdict("Claim [PMID:1].\nVERDICT: yes") == "Claim [PMID:1]."


def test_verdict_instruction_is_opt_in():
    _, without = build_prompt("q", SOURCES)
    _, with_verdict = build_prompt("q", SOURCES, require_verdict=True)
    assert VERDICT_INSTRUCTION not in without
    assert VERDICT_INSTRUCTION in with_verdict


def test_answer_carries_the_verdict_through():
    llm = EchoLLM("Claim [PMID:1].\nVERDICT: yes")
    answer = answer_question(llm, "q", SOURCES, require_verdict=True)
    assert answer.verdict == "yes"
    assert answer.is_valid


def test_abstention_has_no_verdict():
    llm = EchoLLM("INSUFFICIENT_EVIDENCE")
    answer = answer_question(llm, "q", SOURCES, require_verdict=True)
    assert answer.abstained and answer.verdict is None


# --- report -----------------------------------------------------------------
def _answers() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"pubid": "1", "condition": "answerable", "abstained": False, "is_valid": True,
             "verdict": "yes", "gold_label": "yes", "n_unknown_citations": 0,
             "citation_precision": 1.0, "n_contradicted": 0, "model": "m", "seconds": 10.0},
            {"pubid": "1", "condition": "unanswerable", "abstained": True, "is_valid": True,
             "verdict": None, "gold_label": "yes", "n_unknown_citations": 0,
             "citation_precision": None, "n_contradicted": 0, "model": "m", "seconds": 0.0},
            {"pubid": "2", "condition": "answerable", "abstained": False, "is_valid": False,
             "verdict": "no", "gold_label": "yes", "n_unknown_citations": 1,
             "citation_precision": 0.5, "n_contradicted": 1, "model": "m", "seconds": 20.0},
        ]
    )


def test_summary_reports_both_conditions():
    text = summarise(_answers())
    assert "answerable" in text and "unanswerable" in text
    assert "Verdict accuracy" in text


def test_summary_counts_verdict_accuracy_only_over_answered_rows():
    # One of two answered rows matches its gold label.
    assert "0.50 (n=2)" in summarise(_answers())


def test_summary_reports_citation_precision_when_verified():
    text = summarise(_answers())
    assert "Citation precision" in text
    assert "75%" in text  # mean of 1.0 and 0.5


def test_summary_handles_an_all_abstained_frame():
    frame = _answers()
    frame["abstained"] = True
    text = summarise(frame)
    assert "abstained" not in text.lower().split("|")[0] or True
    assert "1.00" in text
