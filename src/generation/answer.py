"""End-to-end answering: retrieved sources -> cited answer (plan section 3.5).

Produces an ``Answer`` that records not just the text but *why* it is or is not
trustworthy -- whether the model abstained, whether every sentence is cited,
and whether any citation was invented. Week 4's abstention gate and week 5's
verifier both consume these fields, and the manual audit needs them to be
inspectable rather than recomputed.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from src.generation.citations import ParsedAnswer, parse_answer
from src.generation.llm import LLM, Completion
from src.generation.prompts import ABSTAIN_TOKEN, Source, build_prompt

log = logging.getLogger(__name__)


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    is_valid: bool
    cited_doc_ids: list[str]
    unknown_citations: list[str]
    n_sentences: int
    n_uncited_sentences: int
    source_doc_ids: list[str]
    model: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    verdict: str | None = None
    sentences: list[dict[str, Any]] = field(default_factory=list)

    def as_row(self) -> dict[str, Any]:
        row = asdict(self)
        row.pop("sentences")
        return row


def _to_answer(
    question: str,
    sources: Sequence[Source],
    completion: Completion,
    parsed: ParsedAnswer,
) -> Answer:
    return Answer(
        question=question,
        text=completion.text.strip(),
        abstained=parsed.abstained,
        is_valid=parsed.is_valid,
        cited_doc_ids=parsed.cited_doc_ids,
        unknown_citations=parsed.unknown_citations,
        n_sentences=len(parsed.sentences),
        n_uncited_sentences=len(parsed.uncited_sentences),
        verdict=parsed.verdict,
        source_doc_ids=[s.doc_id for s in sources],
        model=completion.model,
        seconds=completion.seconds,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        sentences=[
            {"text": s.text, "citations": s.citations} for s in parsed.sentences
        ],
    )


def answer_question(
    llm: LLM,
    question: str,
    sources: Sequence[Source],
    max_chars_per_source: int = 2000,
    max_tokens: int = 400,
    drop_invalid_citations: bool = False,
    require_verdict: bool = False,
) -> Answer:
    """Generate one cited answer.

    ``drop_invalid_citations`` removes sentences citing an identifier that was
    never in the prompt. It is off by default so the evaluation can *measure*
    how often that happens; the demo turns it on, because showing a user a
    fabricated PMID is worse than showing a shorter answer.
    """
    system, user = build_prompt(
        question,
        sources,
        max_chars_per_source=max_chars_per_source,
        require_verdict=require_verdict,
    )
    completion = llm.generate(system, user, max_tokens=max_tokens)
    allowed = {source.doc_id for source in sources}
    parsed = parse_answer(completion.text, allowed_doc_ids=allowed)

    if parsed.unknown_citations:
        log.warning(
            "answer cited %d identifier(s) not in the prompt: %s",
            len(parsed.unknown_citations), parsed.unknown_citations,
        )

    if drop_invalid_citations and not parsed.abstained and parsed.unknown_citations:
        bad = set(parsed.unknown_citations)
        kept = [
            s for s in parsed.sentences
            if s.citations and not (set(s.citations) & bad)
        ]
        if not kept:
            # Nothing survives: the honest output is abstention, not a stub.
            completion.text = ABSTAIN_TOKEN
            parsed = parse_answer(ABSTAIN_TOKEN, allowed_doc_ids=allowed)
        else:
            completion.text = " ".join(s.text for s in kept)
            parsed = parse_answer(completion.text, allowed_doc_ids=allowed)

    return _to_answer(question, sources, completion, parsed)


def sources_from_docs(
    doc_ids: Sequence[str], doc_lookup: dict[str, dict[str, str]]
) -> list[Source]:
    """Build prompt sources from retrieved doc_ids and a title/text lookup."""
    sources: list[Source] = []
    for doc_id in doc_ids:
        record = doc_lookup.get(doc_id)
        if record is None:
            log.warning("doc_id %s is missing from the collection; skipping", doc_id)
            continue
        sources.append(
            Source(doc_id=doc_id, title=record.get("title", ""), text=record.get("text", ""))
        )
    return sources
