"""Tests for prompting, citation parsing, and the answer pipeline.

No LLM is called: ``EchoLLM`` replays fixed strings, several of which are real
outputs observed from llama3.2 during week-3 testing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.answer import answer_question, sources_from_docs  # noqa: E402
from src.generation.citations import (  # noqa: E402
    extract_citations,
    parse_answer,
    split_sentences,
)
from src.generation.llm import EchoLLM  # noqa: E402
from src.generation.prompts import ABSTAIN_TOKEN, Source, build_prompt  # noqa: E402

SOURCES = [
    Source("31185157", "Oral Semaglutide and Cardiovascular Outcomes", "BACKGROUND: Safety data."),
    Source("HCPM:00082460", "JARDIANCE - CONTRAINDICATIONS", "Contraindicated in hypersensitivity."),
]
ALLOWED = {"31185157", "HCPM:00082460"}


# --- prompts ----------------------------------------------------------------
def test_prompt_lists_only_the_citations_that_are_allowed():
    _, user = build_prompt("Does it work?", SOURCES)
    assert "[PMID:31185157]" in user
    assert "[HCPM:00082460]" in user
    assert ABSTAIN_TOKEN in user


def test_monograph_and_abstract_get_different_citation_forms():
    assert SOURCES[0].citation == "[PMID:31185157]"
    assert SOURCES[1].citation == "[HCPM:00082460]"


def test_empty_source_list_demands_abstention():
    _, user = build_prompt("Does it work?", [])
    assert "No sources were retrieved" in user
    assert ABSTAIN_TOKEN in user


def test_long_sources_are_truncated_per_source_not_globally():
    long_sources = [Source(str(i), "t", "word " * 2000) for i in range(3)]
    _, user = build_prompt("q", long_sources, max_chars_per_source=100)
    # Every source must still be present; none may be crowded out.
    for i in range(3):
        assert f"cite as [PMID:{i}]" in user
    assert user.count("...") == 3


# --- citation extraction ----------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a [PMID:123]", ["123"]),
        ("a [PMID: 123]", ["123"]),
        ("a [pmid:123]", ["123"]),
        ("a [HCPM:00082460]", ["HCPM:00082460"]),
        ("a [HCPM:00082460#7]", ["HCPM:00082460#7"]),
        ("a [PMID:1] b [PMID:1]", ["1"]),
        ("a [PMID:1] b [PMID:2]", ["1", "2"]),
        ("no citation here", []),
    ],
)
def test_extract_citations(text: str, expected: list[str]):
    assert extract_citations(text) == expected


# --- sentence splitting -----------------------------------------------------
def test_decimals_and_abbreviations_do_not_split_sentences():
    text = "The dose was 1.5 mg vs. placebo (p < 0.05) [PMID:1]. Risk fell approx. 20% [PMID:1]."
    assert len(split_sentences(text)) == 2


def test_citation_stays_attached_to_its_sentence():
    parsed = parse_answer("First claim [PMID:31185157]. Second claim [HCPM:00082460].", ALLOWED)
    assert parsed.sentences[0].citations == ["31185157"]
    assert parsed.sentences[1].citations == ["HCPM:00082460"]


# --- abstention detection ---------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        ABSTAIN_TOKEN,
        f"{ABSTAIN_TOKEN} - the sources do not address this.",
        f"**{ABSTAIN_TOKEN}**",
        # Real llama3.2 output: the token arrived *after* a cited non-answer.
        f"I couldn't find any information in the sources [PMID:31185157]. {ABSTAIN_TOKEN}",
    ],
)
def test_abstention_is_detected_wherever_the_token_appears(text: str):
    parsed = parse_answer(text, ALLOWED)
    assert parsed.abstained is True
    assert parsed.is_valid is True, "an abstention is a valid outcome, not a failure"


def test_the_ordinary_word_insufficient_is_not_an_abstention():
    parsed = parse_answer("Evidence is insufficient in scope but positive [PMID:31185157].", ALLOWED)
    assert parsed.abstained is False


# --- validity ---------------------------------------------------------------
def test_invented_citation_is_flagged_invalid():
    parsed = parse_answer("Metformin cuts mortality [PMID:99999999].", ALLOWED)
    assert parsed.unknown_citations == ["99999999"]
    assert parsed.is_valid is False


def test_uncited_sentence_is_flagged_invalid():
    # Observed from llama3.2: a concluding sentence with no citation.
    parsed = parse_answer(
        "It lowers HbA1c [PMID:31185157]. Therefore the effect cannot be determined.", ALLOWED
    )
    assert len(parsed.uncited_sentences) == 1
    assert parsed.is_valid is False


def test_empty_answer_is_not_valid_and_not_an_abstention():
    parsed = parse_answer("", ALLOWED)
    assert parsed.is_valid is False and parsed.abstained is False


# --- answer pipeline --------------------------------------------------------
def test_answer_question_records_structure():
    llm = EchoLLM("Claim one [PMID:31185157]. Claim two [HCPM:00082460].")
    answer = answer_question(llm, "Does it work?", SOURCES)
    assert answer.is_valid and not answer.abstained
    assert answer.n_sentences == 2 and answer.n_uncited_sentences == 0
    assert answer.cited_doc_ids == ["31185157", "HCPM:00082460"]
    assert answer.source_doc_ids == ["31185157", "HCPM:00082460"]


def test_drop_invalid_citations_removes_only_the_bad_sentence():
    llm = EchoLLM("Good claim [PMID:31185157]. Bad claim [PMID:99999999].")
    answer = answer_question(llm, "q", SOURCES, drop_invalid_citations=True)
    assert "99999999" not in answer.text
    assert "Good claim" in answer.text
    assert answer.is_valid


def test_dropping_every_sentence_falls_back_to_abstention():
    llm = EchoLLM("Bad claim [PMID:99999999].")
    answer = answer_question(llm, "q", SOURCES, drop_invalid_citations=True)
    assert answer.abstained is True
    assert answer.text == ABSTAIN_TOKEN


def test_invalid_citations_are_measured_when_dropping_is_off():
    llm = EchoLLM("Bad claim [PMID:99999999].")
    answer = answer_question(llm, "q", SOURCES)
    assert answer.unknown_citations == ["99999999"]
    assert answer.is_valid is False, "the evaluation must see the failure, not a cleaned answer"


def test_sources_from_docs_skips_missing_documents():
    lookup = {"1": {"title": "t", "text": "body"}}
    assert [s.doc_id for s in sources_from_docs(["1", "missing"], lookup)] == ["1"]
