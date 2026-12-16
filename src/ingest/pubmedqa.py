"""Load the PubMedQA labeled split into Parquet.

    python -m src.ingest.pubmedqa --config configs/t2dm.yaml

Writes two tables to ``data/processed/<domain>/``:

``pubmedqa_questions.parquet``
    One row per question: ``pubid`` (which *is* the source article's PMID),
    question, gold label (yes/no/maybe) and the long answer.

``pubmedqa_gold_contexts.parquet``
    One row per gold abstract section, keyed by ``pubid``. This is the
    sentence-level evidence the retrieval metrics (Recall@k, nDCG@k) and the
    citation verifier score against.

The gold PMIDs are the hinge of the whole evaluation design (plan section 4):
indexing those abstracts among the domain distractors gives the *answerable*
set; removing them gives the *unanswerable* set, where the correct behaviour is
to abstain. ``--fetch-gold-abstracts`` pulls the gold abstracts from PubMed in
the same schema as the corpus so they can be concatenated into the index.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Config, load_config
from src.ingest.eutils import EutilsClient
from src.ingest.parse import parse_articleset
from src.ingest.pubmed import to_frame, write_parquet

log = logging.getLogger(__name__)

HF_DATASET = "qiaojin/PubMedQA"
QUESTIONS_NAME = "pubmedqa_questions.parquet"
CONTEXTS_NAME = "pubmedqa_gold_contexts.parquet"
GOLD_ABSTRACTS_NAME = "pubmedqa_gold_abstracts.parquet"

LABELS = ("yes", "no", "maybe")


def load_split(config_name: str = "pqa_labeled", split: str = "train") -> Any:
    """Load PubMedQA from Hugging Face.

    The labeled split ships as a single ``train`` split of 1,000 rows; we make
    our own question-level splits later rather than reusing any published one.
    """
    from datasets import load_dataset  # imported lazily: heavy, week-1 only

    log.info("loading %s (%s/%s) from Hugging Face", HF_DATASET, config_name, split)
    return load_dataset(HF_DATASET, config_name, split=split)


def to_tables(dataset: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the nested HF rows into a questions table and a contexts table."""
    questions: list[dict[str, Any]] = []
    contexts: list[dict[str, Any]] = []

    for row in dataset:
        pubid = str(row["pubid"])
        context = row.get("context") or {}
        sections = list(context.get("contexts") or [])
        labels = list(context.get("labels") or [])
        meshes = list(context.get("meshes") or [])

        questions.append(
            {
                "pubid": pubid,
                "question": (row.get("question") or "").strip(),
                "final_decision": (row.get("final_decision") or "").strip().lower(),
                "long_answer": (row.get("long_answer") or "").strip(),
                "n_context_sections": len(sections),
                "gold_abstract": "\n".join(
                    f"{(labels[i] if i < len(labels) else '').upper()}: {sec}".lstrip(": ")
                    for i, sec in enumerate(sections)
                ),
                "mesh_terms": meshes,
            }
        )
        for i, section in enumerate(sections):
            contexts.append(
                {
                    "pubid": pubid,
                    "section_idx": i,
                    "section_label": (labels[i] if i < len(labels) else "").strip(),
                    "text": section.strip(),
                }
            )

    q_df = pd.DataFrame(questions)
    c_df = pd.DataFrame(contexts)
    return q_df, c_df


def validate(q_df: pd.DataFrame, c_df: pd.DataFrame) -> None:
    """Fail loudly on anything that would quietly corrupt the evaluation."""
    if q_df.empty:
        raise ValueError("PubMedQA questions table is empty")

    dupes = q_df["pubid"].duplicated().sum()
    if dupes:
        raise ValueError(f"{dupes} duplicate pubids: gold evidence would be ambiguous")

    bad_labels = set(q_df["final_decision"].unique()) - set(LABELS)
    if bad_labels:
        raise ValueError(f"unexpected final_decision values: {sorted(bad_labels)}")

    empty_q = int((q_df["question"].str.len() == 0).sum())
    if empty_q:
        raise ValueError(f"{empty_q} questions have empty text")

    no_context = set(q_df["pubid"]) - set(c_df["pubid"])
    if no_context:
        # Without gold context there is no evidence to retrieve or cite, so
        # these rows cannot be scored either way.
        raise ValueError(f"{len(no_context)} questions have no gold context")

    log.info(
        "validated %d questions / %d gold sections; label mix: %s",
        len(q_df),
        len(c_df),
        q_df["final_decision"].value_counts().to_dict(),
    )


def fetch_gold_abstracts(cfg: Config, pubids: list[str]) -> pd.DataFrame:
    """Fetch the gold articles from PubMed in the *corpus* schema.

    PubMedQA ships the abstract text already, but the index needs the same
    columns as the distractors (journal, year, publication types, MeSH) so the
    two can be concatenated without a schema mismatch -- and so a retrieved
    gold document is indistinguishable from a distractor at query time.
    """
    cache_dir = cfg.raw_dir / "pubmed_xml"
    records: list[dict[str, Any]] = []
    with EutilsClient(cache_dir=cache_dir) as client:
        for offset, xml in client.efetch_pmids(pubids):
            records.extend(parse_articleset(xml))
            log.info("gold abstracts: %d/%d fetched", min(offset + 200, len(pubids)), len(pubids))

    df = to_frame(records, source="pubmed_gold")
    missing = set(pubids) - set(df["pmid"])
    if missing:
        # Expected for a handful: PMIDs get retracted or merged over time.
        log.warning(
            "%d/%d gold PMIDs returned nothing from PubMed (e.g. %s)",
            len(missing), len(pubids), sorted(missing)[:5],
        )
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--pubmedqa-config", default=None, help="override eval.pubmedqa_config")
    parser.add_argument(
        "--fetch-gold-abstracts",
        action="store_true",
        help="also fetch gold articles from PubMed in the corpus schema",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    config_name = args.pubmedqa_config or cfg.section("eval").get(
        "pubmedqa_config", "pqa_labeled"
    )

    dataset = load_split(config_name)
    q_df, c_df = to_tables(dataset)
    validate(q_df, c_df)

    write_parquet(q_df, cfg.processed_dir / QUESTIONS_NAME)
    write_parquet(c_df, cfg.processed_dir / CONTEXTS_NAME)

    if args.fetch_gold_abstracts:
        gold = fetch_gold_abstracts(cfg, q_df["pubid"].tolist())
        write_parquet(gold, cfg.processed_dir / GOLD_ABSTRACTS_NAME)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
