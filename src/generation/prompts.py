"""Prompt construction for citation-grounded answering (plan section 3.5).

Two hard requirements shape the prompt:

1. **Every sentence carries a citation** in the form ``[PMID:12345]`` (or
   ``[HCPM:00082460]`` for a monograph section), so the citation verifier in
   week 5 has a sentence-to-source mapping to check rather than a bibliography
   to guess at.
2. **``INSUFFICIENT_EVIDENCE`` is an allowed answer.** The abstention gate
   (week 4) is a calibrated classifier over retrieval features, but the model
   also needs an in-band way to decline -- otherwise a 7B model asked an
   unanswerable question will produce a confident, well-cited, wrong answer,
   and the only thing the gate can do is suppress it after the fact.

The context block numbers sources and repeats the identifier next to the text,
because a model given "Source 3" will cite "[3]" unless the PMID is the most
available token at the point of writing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

# Kept short and imperative: a 7-8B model follows a compact contract far more
# reliably than a long one, and every token here competes with the evidence.
SYSTEM_PROMPT = """\
You are a clinical evidence assistant. You answer only from the sources given \
to you.

Rules:
1. Every sentence of your answer MUST end with a citation naming the source it \
comes from, like [PMID:31185157] or [HCPM:00082460]. Cite the specific source \
that supports that sentence.
2. Use ONLY the sources provided. Never cite a source that is not listed, and \
never use outside knowledge.
3. If the sources do not contain enough information to answer, reply with \
exactly: INSUFFICIENT_EVIDENCE
4. Be concise: at most 4 sentences.
5. Do not give patient-specific advice, diagnosis, or dosing recommendations \
for an individual.\
"""

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"


@dataclass(frozen=True)
class Source:
    """One retrieved document as the prompt sees it."""

    doc_id: str
    title: str
    text: str

    @property
    def citation(self) -> str:
        """``[PMID:123]`` for abstracts, ``[HCPM:...]`` for monographs."""
        if self.doc_id.startswith("HCPM:"):
            return f"[{self.doc_id}]"
        return f"[PMID:{self.doc_id}]"


def format_sources(sources: Sequence[Source], max_chars_per_source: int = 2000) -> str:
    """Render the context block.

    Truncation is per source rather than over the whole block so that one long
    monograph section cannot crowd the others out of the window entirely.
    """
    blocks = []
    for i, source in enumerate(sources, start=1):
        body = source.text.strip()
        if len(body) > max_chars_per_source:
            body = body[:max_chars_per_source].rsplit(" ", 1)[0] + " ..."
        header = f"Source {i} -- cite as {source.citation}"
        if source.title:
            header += f"\nTitle: {source.title.strip()}"
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


# PubMedQA grades answers as yes / no / maybe. Asking for that verdict on its
# own final line makes accuracy measurable without parsing prose for sentiment;
# it is opt-in so the demo keeps clean prose.
VERDICT_INSTRUCTION = (
    "Finally, on a new line, give your overall verdict as exactly one of: "
    "VERDICT: yes | VERDICT: no | VERDICT: maybe"
)


def build_prompt(
    question: str,
    sources: Sequence[Source],
    max_chars_per_source: int = 2000,
    require_verdict: bool = False,
) -> tuple[str, str]:
    """Return ``(system_prompt, user_prompt)``."""
    if not sources:
        # Asking with no context at all: the only correct answer is abstention,
        # and saying so explicitly beats hoping the model infers it.
        user = (
            f"Question: {question.strip()}\n\n"
            "No sources were retrieved for this question.\n"
            f"Answer with exactly: {ABSTAIN_TOKEN}"
        )
        return SYSTEM_PROMPT, user

    context = format_sources(sources, max_chars_per_source=max_chars_per_source)
    allowed = ", ".join(source.citation for source in sources)
    user = (
        f"Sources:\n\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        f"Answer using only the sources above. The only citations you may use "
        f"are: {allowed}. End every sentence with its citation, or reply "
        f"{ABSTAIN_TOKEN} if the sources do not answer the question."
    )
    if require_verdict:
        user += f"\n\n{VERDICT_INSTRUCTION}"
    return SYSTEM_PROMPT, user
