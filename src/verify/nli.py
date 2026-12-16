"""Citation verification by natural-language inference (plan section 3.7).

``src/generation/citations.py`` checks that a sentence *has* a citation and
that the identifier was really in the prompt. That is necessary and not
sufficient: a model can attach a perfectly real PMID to a claim the abstract
does not make. This module checks the remaining half -- does the cited text
actually entail the sentence?

Each (sentence, cited source) pair is run through an MNLI classifier with the
source as premise and the sentence as hypothesis. Three outcomes matter:

* **entailment** -- supported.
* **neutral** -- the source neither supports nor contradicts it. This is the
  common failure, not contradiction: models pad answers with plausible clinical
  background the abstract never mentions.
* **contradiction** -- the source says the opposite. Rare and serious.

A sentence is supported if *any* of its citations entails it, since a sentence
may legitimately cite several sources where only one carries the claim.

Note on premise length. The first version of this module scored claims against
*windows* of the source only, on the assumption that MNLI checkpoints need
short premises. Measured on deberta-base-mnli, that was wrong and actively
harmful: the full abstract as premise separates the classes cleanly
(entailment 0.98 supported / 0.02 contradicted / 0.00 unsupported) while
windowing scored the same supported claim at 0.05 -- because the window that
contained the CONCLUSIONS sentence, where the claim actually lives, was never
generated. Both the whole source and its windows are now scored and the best
match wins: the full text handles abstracts, the windows handle monograph
sections that exceed the 512-token limit.

Citation markers are stripped from the hypothesis before scoring; "[PMID:123]"
is a token MNLI never saw in training.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "microsoft/deberta-base-mnli"
ENTAILMENT = "entailment"
NEUTRAL = "neutral"
CONTRADICTION = "contradiction"


@dataclass
class SentenceVerdict:
    sentence: str
    citations: list[str]
    label: str
    entailment_score: float
    per_citation: dict[str, float] = field(default_factory=dict)

    @property
    def supported(self) -> bool:
        return self.label == ENTAILMENT


@dataclass
class AnswerVerdict:
    verdicts: list[SentenceVerdict]

    @property
    def n_sentences(self) -> int:
        return len(self.verdicts)

    @property
    def n_supported(self) -> int:
        return sum(1 for v in self.verdicts if v.supported)

    @property
    def n_contradicted(self) -> int:
        return sum(1 for v in self.verdicts if v.label == CONTRADICTION)

    @property
    def citation_precision(self) -> float:
        """Share of cited sentences the cited text actually supports."""
        if not self.verdicts:
            return float("nan")
        return self.n_supported / self.n_sentences

    @property
    def mean_entailment(self) -> float:
        if not self.verdicts:
            return float("nan")
        return float(np.mean([v.entailment_score for v in self.verdicts]))


def split_windows(text: str, window_sentences: int = 3, stride: int = 2) -> list[str]:
    """Overlapping sentence windows to use as NLI premises.

    The final window always reaches the end of the text. A plain
    ``range(0, n - window + 1, stride)`` silently drops the tail whenever the
    sentence count is not aligned to the stride -- and in a structured abstract
    the tail is CONCLUSIONS, the one sentence a claim is most likely to come
    from.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return []
    if len(sentences) <= window_sentences:
        return [" ".join(sentences)]

    windows: list[str] = []
    for start in range(0, len(sentences) - window_sentences + 1, stride):
        windows.append(" ".join(sentences[start : start + window_sentences]))
    tail = " ".join(sentences[-window_sentences:])
    if tail not in windows:
        windows.append(tail)
    return windows


def strip_citations(sentence: str) -> str:
    """Remove "[PMID:123]" style markers before NLI scoring."""
    return re.sub(r"\[\s*(?:PMID|HCPM)\s*:[^\]]*\]", "", sentence, flags=re.I).strip()


class NLIVerifier:
    """MNLI entailment scoring for (source, claim) pairs."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_length: int = 512,
        threads: int | None = None,
        entailment_threshold: float = 0.5,
    ) -> None:
        import torch

        torch.set_num_threads(threads or os.cpu_count() or 4)
        self.model_name = model_name
        self.max_length = max_length
        self.entailment_threshold = entailment_threshold
        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tok = None
        self._model = None
        self._label_order: list[str] = []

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
        # Label order differs between MNLI checkpoints; read it off the config
        # rather than assuming the usual (contradiction, neutral, entailment).
        id2label = self._model.config.id2label or {}
        self._label_order = [str(id2label[i]).lower() for i in sorted(id2label)]
        log.info("loaded %s on %s, labels=%s", self.model_name, self._device, self._label_order)

    def score_pairs(
        self, premises: Sequence[str], hypotheses: Sequence[str], batch_size: int = 8
    ) -> np.ndarray:
        """Probability matrix, one row per pair, columns in ``_label_order``."""
        if len(premises) != len(hypotheses):
            raise ValueError(f"{len(premises)} premises vs {len(hypotheses)} hypotheses")
        if not premises:
            return np.zeros((0, 3), dtype="float32")
        self._load()

        out = []
        for start in range(0, len(premises), batch_size):
            encoded = self._tok(
                list(premises[start : start + batch_size]),
                list(hypotheses[start : start + batch_size]),
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self._device)
            with self._torch.no_grad():
                logits = self._model(**encoded).logits
            out.append(self._torch.softmax(logits, dim=-1).float().cpu().numpy())
        return np.vstack(out).astype("float32")

    def _label_index(self, name: str) -> int:
        for i, label in enumerate(self._label_order):
            if label.startswith(name[:5]):
                return i
        raise ValueError(f"model has no {name!r} label; got {self._label_order}")

    def verify_sentence(
        self,
        sentence: str,
        cited_texts: dict[str, str],
        batch_size: int = 8,
    ) -> SentenceVerdict:
        """Check one sentence against each source it cites."""
        if not cited_texts:
            return SentenceVerdict(sentence, [], NEUTRAL, 0.0, {})

        premises: list[str] = []
        owners: list[str] = []
        for doc_id, text in cited_texts.items():
            # Whole source first, then windows: whichever supports the claim
            # best decides. The whole source is usually the stronger premise.
            candidates = [text.strip()] + [w for w in split_windows(text) if w != text.strip()]
            for candidate in candidates or [""]:
                premises.append(candidate)
                owners.append(doc_id)

        hypothesis = strip_citations(sentence)
        probabilities = self.score_pairs(premises, [hypothesis] * len(premises), batch_size)
        self._load()
        entail_idx = self._label_index(ENTAILMENT)
        contra_idx = self._label_index(CONTRADICTION)

        per_citation: dict[str, float] = {}
        best_contradiction = 0.0
        for doc_id, row in zip(owners, probabilities):
            # Best window wins: the claim only needs one passage to support it.
            per_citation[doc_id] = max(per_citation.get(doc_id, 0.0), float(row[entail_idx]))
            best_contradiction = max(best_contradiction, float(row[contra_idx]))

        best_entailment = max(per_citation.values()) if per_citation else 0.0
        if best_entailment >= self.entailment_threshold:
            label = ENTAILMENT
        elif best_contradiction >= self.entailment_threshold:
            label = CONTRADICTION
        else:
            label = NEUTRAL

        return SentenceVerdict(
            sentence=sentence,
            citations=list(cited_texts),
            label=label,
            entailment_score=best_entailment,
            per_citation=per_citation,
        )

    def verify_answer(
        self,
        sentences: Sequence[dict[str, object]],
        doc_text: dict[str, str],
        batch_size: int = 8,
    ) -> AnswerVerdict:
        """Verify every sentence of a parsed answer."""
        verdicts = []
        for sentence in sentences:
            text = str(sentence.get("text", ""))
            citations = [str(c) for c in (sentence.get("citations") or [])]
            cited_texts = {c: doc_text[c] for c in citations if c in doc_text}
            verdicts.append(self.verify_sentence(text, cited_texts, batch_size=batch_size))
        return AnswerVerdict(verdicts=verdicts)
