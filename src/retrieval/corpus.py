"""Assemble the document collection that retrieval runs against.

Two collections exist, and keeping them straight is the whole point of this
module (see README, "Evaluation corpus design"):

``eval``
    1,000 PubMedQA gold abstracts + their ELink neighbour distractors. This is
    what Recall@k and nDCG@k are measured on, because every question has its
    gold abstract here *and* topical competition.

``app``
    The T2DM domain corpus plus Health Canada monograph sections -- what the
    demo answers from. Not used for the retrieval metrics.

A document is one abstract (plan section 3.3) or one monograph section.

**Titles are excluded from the eval index by default.** PubMedQA was built by
turning article titles that end in a question mark into questions, so the
question and its gold article's title are usually the same string: measured
over all 1,000 questions, the median normalised similarity is 1.00 and 78%
score >= 0.95. Indexing titles therefore lets any lexical retriever find the
gold abstract by exact title match, which would report ~perfect Recall@10 while
measuring nothing. ``include_title=True`` is kept so the leak can be quantified
as an ablation row rather than hidden. The ``app`` collection keeps titles --
real user questions are not copied from titles, so there is no leak there.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import Config

log = logging.getLogger(__name__)

PUBMED_NAME = "pubmed_abstracts.parquet"
GOLD_NAME = "pubmedqa_gold_abstracts.parquet"
NEIGHBOR_NAME = "neighbor_abstracts.parquet"
MONOGRAPH_NAME = "monograph_sections.parquet"
QUESTIONS_NAME = "pubmedqa_questions.parquet"

# Columns every collection exposes, whatever it was built from.
DOC_COLUMNS = ["doc_id", "title", "text", "source"]


@dataclass
class Collection:
    """Documents plus the lookup retrieval needs."""

    docs: pd.DataFrame
    name: str = "eval"
    include_title: bool = False

    def __len__(self) -> int:
        return len(self.docs)

    @property
    def doc_ids(self) -> list[str]:
        return self.docs["doc_id"].tolist()

    @property
    def index_text(self) -> list[str]:
        """The text actually indexed -- see the module docstring on titles."""
        body = self.docs["text"].fillna("").str.strip()
        if not self.include_title:
            return body.tolist()
        return (
            self.docs["title"].fillna("").str.strip() + "\n" + body
        ).str.strip().tolist()

    def position_of(self) -> dict[str, int]:
        return {doc_id: i for i, doc_id in enumerate(self.docs["doc_id"])}


def _require(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- see README 'Rebuilding the data'")
    return pd.read_parquet(path)


def _from_abstracts(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "doc_id": df["pmid"].astype(str),
            "title": df["title"].fillna(""),
            "text": df["abstract"].fillna(""),
            "source": source,
        }
    )
    return out


def _from_monographs(df: pd.DataFrame) -> pd.DataFrame:
    # One doc per (monograph, section); the title names the drug and the
    # section so a citation reads as "JARDIANCE - CONTRAINDICATIONS".
    return pd.DataFrame(
        {
            "doc_id": df["doc_id"].astype(str) + "#" + df["section_number"].astype("string").fillna(
                df["canonical_section"]
            ),
            "title": df["brand_name"].fillna("") + " - " + df["section_title"].fillna(""),
            "text": df["text"].fillna(""),
            "source": "health_canada_monograph",
        }
    )


def load_collection(
    cfg: Config, which: str = "eval", include_title: bool | None = None
) -> Collection:
    """Build the ``eval`` or ``app`` collection from the processed Parquet.

    ``include_title`` defaults to False for ``eval`` (the PubMedQA title leak)
    and True for ``app``.
    """
    d = cfg.processed_dir
    if which == "eval":
        gold = _from_abstracts(_require(d / GOLD_NAME), "gold")
        neighbours = _from_abstracts(_require(d / NEIGHBOR_NAME), "distractor")
        docs = pd.concat([gold, neighbours], ignore_index=True)
    elif which == "app":
        corpus = _from_abstracts(_require(d / PUBMED_NAME), "pubmed")
        monographs = _from_monographs(_require(d / MONOGRAPH_NAME))
        docs = pd.concat([corpus, monographs], ignore_index=True)
    else:
        raise ValueError(f"unknown collection {which!r} (use 'eval' or 'app')")

    before = len(docs)
    # A neighbour can also be a gold article for another question; gold wins so
    # the gold copy is never shadowed by a duplicate marked 'distractor'.
    docs = docs.drop_duplicates(subset="doc_id", keep="first").reset_index(drop=True)
    if len(docs) != before:
        log.info("dropped %d duplicate doc_ids from %r collection", before - len(docs), which)

    docs = docs[docs["text"].str.len() > 0].reset_index(drop=True)
    if include_title is None:
        include_title = which == "app"
    log.info(
        "%r collection: %d documents (%s), titles %s",
        which,
        len(docs),
        docs["source"].value_counts().to_dict(),
        "indexed" if include_title else "excluded",
    )
    return Collection(docs=docs[DOC_COLUMNS], name=which, include_title=include_title)


def load_questions(cfg: Config) -> pd.DataFrame:
    """PubMedQA questions with the gold doc_id retrieval must find."""
    q = _require(cfg.processed_dir / QUESTIONS_NAME)
    q["pubid"] = q["pubid"].astype(str)
    q["gold_doc_id"] = q["pubid"]
    return q
