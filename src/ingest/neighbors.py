"""Build the retrieval index's distractor pool from each gold article's own
PubMed neighbourhood.

    python -m src.ingest.neighbors --config configs/t2dm.yaml

Why not just use the domain corpus. PubMedQA's 1,000 labeled questions span all
of biomedicine -- only ~30 carry a diabetes MeSH term -- so a single-domain
distractor pool leaves almost every gold abstract as the only article of its
subject in the index, and retrieval scores whatever it likes. Pulling each gold
article's ELink ``pubmed_pubmed`` neighbours instead gives every question a pool
of topically adjacent distractors: the hardest honest retrieval test available
for free, and it keeps all 1,000 questions in play.

Writes two tables to ``data/processed/<domain>/``:

``neighbor_links.parquet``
    ``(pubid, neighbor_pmid, rank)`` -- which distractors came from which gold
    article. Week 4 needs this to build the *unanswerable* set: removing a gold
    abstract is not enough if its near-duplicate neighbours stay in the index.

``neighbor_abstracts.parquet``
    The neighbour articles in the same schema as the corpus, ready to
    concatenate into the index.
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
from src.ingest.pubmed import filter_corpus, to_frame, write_parquet
from src.ingest.pubmedqa import GOLD_ABSTRACTS_NAME, QUESTIONS_NAME

log = logging.getLogger(__name__)

LINKS_NAME = "neighbor_links.parquet"
ABSTRACTS_NAME = "neighbor_abstracts.parquet"


def load_gold_pubids(cfg: Config) -> list[str]:
    path = cfg.processed_dir / QUESTIONS_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run `python -m src.ingest.pubmedqa` first"
        )
    return pd.read_parquet(path, columns=["pubid"])["pubid"].astype(str).tolist()


def build_links(
    client: EutilsClient, pubids: list[str], per_source: int
) -> pd.DataFrame:
    """Gold PMID -> ranked neighbour PMIDs, as a long table."""
    neighbours = client.elink_neighbors(pubids, max_per_source=per_source)
    rows = [
        {"pubid": source, "neighbor_pmid": pmid, "rank": rank}
        for source, links in neighbours.items()
        for rank, pmid in enumerate(links, start=1)
    ]
    df = pd.DataFrame(rows)
    resolved = df["pubid"].nunique() if not df.empty else 0
    log.info(
        "%d gold articles -> %d neighbour links (%d unique PMIDs); %d gold articles had none",
        resolved,
        len(df),
        df["neighbor_pmid"].nunique() if not df.empty else 0,
        len(pubids) - resolved,
    )
    return df


def fetch_neighbor_abstracts(
    cfg: Config, client: EutilsClient, pmids: list[str]
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for offset, xml in client.efetch_pmids(pmids):
        records.extend(parse_articleset(xml))
        log.info("neighbours: %d/%d fetched", min(offset + 200, len(pmids)), len(pmids))
    return to_frame(records, source="pubmed_neighbor")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument(
        "--per-source", type=int, default=None, help="override eval.neighbors_per_source"
    )
    parser.add_argument("--limit-gold", type=int, default=None, help="cap gold articles (smoke test)")
    parser.add_argument("--min-abstract-chars", type=int, default=200)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    per_source = args.per_source or int(cfg.section("eval").get("neighbors_per_source", 40))

    pubids = load_gold_pubids(cfg)
    if args.limit_gold:
        pubids = pubids[: args.limit_gold]
    log.info("building neighbour pool for %d gold articles (<=%d each)", len(pubids), per_source)

    with EutilsClient(cache_dir=cfg.raw_dir / "pubmed_xml") as client:
        links = build_links(client, pubids, per_source)
        if links.empty:
            log.error("no neighbours returned; nothing to write")
            return 1

        # The gold abstracts are indexed separately; a neighbour that is itself
        # a gold article must not be duplicated into the distractor pool.
        gold_path = cfg.processed_dir / GOLD_ABSTRACTS_NAME
        known = set(pubids)
        if gold_path.exists():
            known |= set(pd.read_parquet(gold_path, columns=["pmid"])["pmid"].astype(str))
        to_fetch = sorted(set(links["neighbor_pmid"]) - known)
        log.info(
            "fetching %d unique neighbours (%d skipped as gold articles)",
            len(to_fetch), links["neighbor_pmid"].nunique() - len(to_fetch),
        )
        abstracts = fetch_neighbor_abstracts(cfg, client, to_fetch)

    abstracts = filter_corpus(abstracts, min_abstract_chars=args.min_abstract_chars)
    write_parquet(links, cfg.processed_dir / LINKS_NAME)
    write_parquet(abstracts, cfg.processed_dir / ABSTRACTS_NAME)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
