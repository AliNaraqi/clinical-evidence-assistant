"""Build the labeled answerable / unanswerable benchmark (plan section 4).

The *answerable* condition is the ordinary run: the gold abstract is in the
index and the correct behaviour is to answer. The *unanswerable* condition
removes the gold abstract **and its near-duplicate neighbours**, so the correct
behaviour is to abstain. Dropping only the gold article would not work: its
ELink neighbours are topically adjacent by construction, and several are close
enough to support the same claim, which would make "unanswerable" questions
quietly answerable and flatter the gate.

Implementation note. The unanswerable condition is produced by *filtering the
saved ranked lists* rather than rebuilding the FAISS/BM25 index per question --
1,000 indexes is not affordable, and for the ranks that matter the two are
equivalent. The approximation: after removing *r* documents from a depth-100
list, the tail is 100-*r* deep instead of 100, so metrics at k <= 10 are exact
while Recall@100 is slightly pessimistic. ``removed_from_top_k`` is recorded per
row so this stays visible rather than assumed.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config

log = logging.getLogger(__name__)

NEIGHBOR_LINKS = "neighbor_links.parquet"
ANSWERABLE = 1
UNANSWERABLE = 0


def load_neighbour_map(cfg: Config, max_rank: int | None = None) -> dict[str, set[str]]:
    """``pubid -> set of neighbour PMIDs`` to strip for that question.

    ``max_rank`` keeps only the closest neighbours. All 40 are near-duplicates
    in the sense that matters here (same topic, same era), so the default is to
    remove every one.
    """
    path = cfg.processed_dir / NEIGHBOR_LINKS
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run src.ingest.neighbors first")
    links = pd.read_parquet(path)
    if max_rank is not None:
        links = links[links["rank"] <= max_rank]
    grouped = links.groupby("pubid")["neighbor_pmid"].apply(set).to_dict()
    log.info(
        "neighbour map: %d questions, %.1f neighbours each on average",
        len(grouped), float(np.mean([len(v) for v in grouped.values()])) if grouped else 0.0,
    )
    return {str(k): {str(x) for x in v} for k, v in grouped.items()}


def build_examples(
    run: pd.DataFrame,
    neighbours: dict[str, set[str]],
    top_k: int = 10,
) -> pd.DataFrame:
    """Two rows per question: one answerable, one unanswerable.

    Both carry the ranked doc_ids and scores the gate will featurise, so the
    only difference between the conditions is which documents survived.
    """
    rows: list[dict[str, object]] = []

    for record in run.itertuples():
        pubid = str(record.pubid)
        gold = str(record.gold_doc_id)
        doc_ids = [str(d) for d in record.top_doc_ids]
        scores = [float(s) for s in record.top_scores]

        # --- answerable: the run exactly as retrieved ----------------------
        rows.append(
            {
                "pubid": pubid,
                "condition": "answerable",
                "label": ANSWERABLE,
                "gold_doc_id": gold,
                "question": record.question,
                "doc_ids": doc_ids[:top_k],
                "scores": scores[:top_k],
                "gold_in_top_k": gold in doc_ids[:top_k],
                "removed_from_top_k": 0,
                "depth_available": len(doc_ids),
            }
        )

        # --- unanswerable: gold + its neighbours stripped ------------------
        strip = {gold} | neighbours.get(pubid, set())
        kept = [(d, s) for d, s in zip(doc_ids, scores) if d not in strip]
        removed_in_head = sum(1 for d in doc_ids[:top_k] if d in strip)
        rows.append(
            {
                "pubid": pubid,
                "condition": "unanswerable",
                "label": UNANSWERABLE,
                "gold_doc_id": gold,
                "question": record.question,
                "doc_ids": [d for d, _ in kept[:top_k]],
                "scores": [s for _, s in kept[:top_k]],
                "gold_in_top_k": False,
                "removed_from_top_k": removed_in_head,
                "depth_available": len(kept),
            }
        )

    df = pd.DataFrame(rows)
    answerable = df[df["condition"] == "answerable"]
    log.info(
        "built %d examples (%d answerable / %d unanswerable); "
        "gold retrieved in top-%d for %.1f%% of answerable questions",
        len(df), len(answerable), len(df) - len(answerable), top_k,
        100 * answerable["gold_in_top_k"].mean(),
    )
    log.info(
        "unanswerable rows lost %.1f documents from the top-%d on average",
        float(df[df["condition"] == "unanswerable"]["removed_from_top_k"].mean()), top_k,
    )
    return df


def build_from_run(
    cfg: Config, run_path: Path, top_k: int = 10, max_neighbour_rank: int | None = None
) -> pd.DataFrame:
    if not run_path.exists():
        raise FileNotFoundError(f"{run_path} not found -- run src.eval.run_retrieval first")
    run = pd.read_parquet(run_path)
    if "top_scores" not in run.columns:
        raise ValueError(
            f"{run_path.name} has no scores (fused runs do not carry them); "
            "use a first-stage run such as bm25_notitle"
        )
    return build_examples(run, load_neighbour_map(cfg, max_rank=max_neighbour_rank), top_k=top_k)
