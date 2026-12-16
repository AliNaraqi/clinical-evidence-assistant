"""Parse and validate the citations in a generated answer.

This is the structural half of the citation guarantee: it checks that every
sentence *has* a citation and that every cited identifier was actually in the
prompt. It does **not** check that the cited source supports the claim -- that
is the NLI verifier in week 5 (``src/verify``). Keeping the two apart matters,
because they fail differently: a fabricated PMID is a formatting bug the
pipeline can reject outright, while an unsupported-but-real citation needs a
model to detect.

Sentence splitting is deliberately naive-but-guarded. Clinical text is full of
abbreviations ("vs.", "e.g.", "i.e.", "approx.") and decimals ("1.5 mg",
"p < 0.05") that a plain ``split('.')`` would shatter, inflating the
uncited-sentence count and making the answer look worse than it is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.generation.prompts import ABSTAIN_TOKEN

# [PMID:12345], [PMID: 12345], [HCPM:00082460], [HCPM:00082460#7]
CITATION_RE = re.compile(r"\[\s*(PMID|HCPM)\s*:\s*([0-9A-Za-z_#.\-]+)\s*\]", re.I)

# Abbreviations that end in a period but not a sentence.
_ABBREVIATIONS = (
    "vs.", "e.g.", "i.e.", "etc.", "approx.", "ca.", "cf.", "al.", "Dr.", "Fig.",
    "no.", "No.", "mg.", "kg.", "mL.", "wk.", "mo.", "yr.", "Inc.", "Ltd.",
)
_PLACEHOLDER = "\x00"

# Standalone occurrence of the abstain token, with markdown emphasis tolerated.
_ABSTAIN_RE = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(ABSTAIN_TOKEN)}(?![A-Za-z0-9_])", re.I)


@dataclass
class AnswerSentence:
    text: str
    citations: list[str] = field(default_factory=list)

    @property
    def is_cited(self) -> bool:
        return bool(self.citations)


@dataclass
class ParsedAnswer:
    raw: str
    abstained: bool
    sentences: list[AnswerSentence] = field(default_factory=list)
    unknown_citations: list[str] = field(default_factory=list)
    verdict: str | None = None

    @property
    def uncited_sentences(self) -> list[AnswerSentence]:
        return [s for s in self.sentences if not s.is_cited]

    @property
    def cited_doc_ids(self) -> list[str]:
        seen: list[str] = []
        for sentence in self.sentences:
            for doc_id in sentence.citations:
                if doc_id not in seen:
                    seen.append(doc_id)
        return seen

    @property
    def is_valid(self) -> bool:
        """Structurally sound: abstained, or fully cited with no invented ids."""
        if self.abstained:
            return True
        return (
            bool(self.sentences)
            and not self.uncited_sentences
            and not self.unknown_citations
        )


_VERDICT_RE = re.compile(r"VERDICT\s*:\s*(yes|no|maybe)", re.I)
VERDICTS = ("yes", "no", "maybe")


def extract_verdict(text: str) -> str | None:
    """Pull the final ``VERDICT: yes|no|maybe`` line, if the prompt asked for one.

    The last match wins: a model that restates the instruction before answering
    would otherwise have its echo of the template read as the verdict.
    """
    matches = _VERDICT_RE.findall(text or "")
    return matches[-1].lower() if matches else None


def strip_verdict(text: str) -> str:
    """Remove the verdict line so it is not scored as an uncited sentence."""
    return _VERDICT_RE.sub("", text or "").strip()


def normalise_doc_id(prefix: str, identifier: str) -> str:
    """Map a citation back to the collection's ``doc_id``.

    Abstracts are keyed by bare PMID, monograph sections by ``HCPM:<id>``, so
    the prefix is dropped for one and kept for the other.
    """
    identifier = identifier.strip()
    if prefix.upper() == "HCPM":
        return f"HCPM:{identifier}"
    return identifier


def extract_citations(text: str) -> list[str]:
    """All doc_ids cited in a span, in order, de-duplicated."""
    found: list[str] = []
    for prefix, identifier in CITATION_RE.findall(text):
        doc_id = normalise_doc_id(prefix, identifier)
        if doc_id not in found:
            found.append(doc_id)
    return found


def split_sentences(text: str) -> list[str]:
    """Split into sentences without breaking abbreviations or decimals."""
    protected = text
    for abbreviation in _ABBREVIATIONS:
        protected = protected.replace(abbreviation, abbreviation.replace(".", _PLACEHOLDER))
    # Decimals: a period between two digits is never a sentence end.
    protected = re.sub(r"(?<=\d)\.(?=\d)", _PLACEHOLDER, protected)

    # Split after .!? when followed by whitespace, keeping a trailing citation
    # attached to the sentence it belongs to.
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", protected)
    sentences = []
    for part in parts:
        restored = part.replace(_PLACEHOLDER, ".").strip()
        if restored:
            sentences.append(restored)
    return sentences


def parse_answer(raw: str, allowed_doc_ids: set[str] | None = None) -> ParsedAnswer:
    """Parse a model answer into cited sentences and flag invented citations."""
    text = (raw or "").strip()
    if not text:
        return ParsedAnswer(raw=raw or "", abstained=False, sentences=[])

    # The abstain token can land anywhere, not just at the start. Observed from
    # llama3.2 on an unanswerable question:
    #   "I couldn't find any information ... [PMID:21645374]. INSUFFICIENT_EVIDENCE"
    # Matching only a prefix recorded that as a failed, partly-uncited answer --
    # inverting the label the whole abstention evaluation is built on. So the
    # token counts as abstention wherever it appears as a standalone word.
    if _ABSTAIN_RE.search(text):
        return ParsedAnswer(raw=raw, abstained=True, sentences=[])

    # The verdict line is a grading artefact, not a claim, so it must not be
    # counted as an uncited sentence.
    body = strip_verdict(text)
    sentences = [
        AnswerSentence(text=sentence, citations=extract_citations(sentence))
        for sentence in split_sentences(body)
    ]
    parsed = ParsedAnswer(
        raw=raw, abstained=False, sentences=sentences, verdict=extract_verdict(text)
    )

    if allowed_doc_ids is not None:
        unknown: list[str] = []
        for doc_id in parsed.cited_doc_ids:
            if doc_id not in allowed_doc_ids and doc_id not in unknown:
                unknown.append(doc_id)
        parsed.unknown_citations = unknown
    return parsed
