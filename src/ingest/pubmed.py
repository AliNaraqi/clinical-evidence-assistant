"""Build the PubMed abstract corpus for a domain.

    python -m src.ingest.pubmed --config configs/t2dm.yaml
    python -m src.ingest.pubmed --config configs/t2dm.yaml --limit 500   # smoke test

Output: ``data/processed/<domain>/pubmed_abstracts.parquet``, one row per
article (plan section 3.1). Raw EFetch XML is cached under
``data/raw/<domain>/pubmed_xml`` so re-parsing costs no API calls.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.config import Config, load_config
from src.ingest.eutils import EutilsClient, cache_key_for
from src.ingest.parse import parse_articleset

log = logging.getLogger(__name__)

OUTPUT_NAME = "pubmed_abstracts.parquet"

# Appended to every domain query. NCBI Bookshelf records (StatPearls, LactMed,
# AHRQ reviews) are indexed in PubMed but come back as <PubmedBookArticle> with
# no abstract, so the parser drops them -- after they have already eaten the
# per-year fetch quota. Excluding them at query time keeps the quota real.
# They are also the wrong unit of evidence here: the plan cites abstracts by
# PMID, and a 400-page review chapter is not an abstract.
JOURNAL_ONLY_GUARD = "NOT pubmedbooks[filter]"


def build_query(query: str) -> str:
    """Normalise a config query and apply the journal-only guard."""
    normalised = " ".join(query.split())
    if "pubmedbooks" in normalised.lower():
        return normalised
    return f"({normalised}) {JOURNAL_ONLY_GUARD}"

# Column order of the corpus table. Documented in README; retrieval code reads
# `pmid`, `title`, `abstract`; metadata columns are used for filters/analysis.
COLUMNS = [
    "pmid",
    "title",
    "abstract",
    "journal",
    "journal_abbrev",
    "year",
    "publication_types",
    "mesh_terms",
    "doi",
    "language",
    "source",
]


def to_frame(records: Iterable[dict[str, Any]], source: str = "pubmed") -> pd.DataFrame:
    """Records -> typed, deduplicated DataFrame with a stable column order."""
    df = pd.DataFrame(list(records))
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df["source"] = source
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[COLUMNS]
    df["pmid"] = df["pmid"].astype(str)
    # Int64 (nullable) because `year` is legitimately missing for some records.
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    for col in ("publication_types", "mesh_terms"):
        df[col] = df[col].apply(lambda v: list(v) if isinstance(v, (list, tuple)) else [])
    return df.drop_duplicates(subset="pmid", keep="first").reset_index(drop=True)


def _fetch_window(
    client: EutilsClient,
    query: str,
    quota: int,
    mindate: int | None,
    maxdate: int | None,
    batch_size: int,
) -> list[dict[str, Any]]:
    """ESearch + EFetch one date window, up to ``quota`` records."""
    handle = client.esearch_history(query, retmax=quota, mindate=mindate, maxdate=maxdate)
    n = handle["n_to_fetch"]
    if n == 0:
        return []
    key = cache_key_for(query, mindate, maxdate)
    records: list[dict[str, Any]] = []
    for retstart, xml in client.efetch_batches(
        webenv=handle["webenv"],
        query_key=handle["query_key"],
        n_records=n,
        batch_size=batch_size,
        cache_key=key,
    ):
        records.extend(parse_articleset(xml))
        log.info(
            "  [%s-%s] fetched %d/%d", mindate or "", maxdate or "",
            min(retstart + batch_size, n), n,
        )
    return records


def fetch_corpus(cfg: Config, limit: int | None = None, batch_size: int = 200) -> pd.DataFrame:
    """Fetch the corpus for a domain.

    Sampling matters here. The t2dm query matches ~100k records, far more than
    ``retmax``, and EFetch hands back the result set newest-first -- so a naive
    top-N gives a corpus from a single recent year. That is a bad distractor
    pool: PubMedQA's gold articles span two decades, so a year-skewed index
    makes retrieval look artificially easy (nothing else is from that era) and
    the unanswerable set unrealistic. ``sampling: year_stratified`` spends one
    ESearch per year and takes an equal quota from each instead.
    """
    section = cfg.section("pubmed")
    query = build_query(section["query"])
    retmax = limit if limit is not None else int(section.get("retmax", 30_000))
    sampling = section.get("sampling", "year_stratified")
    mindate, maxdate = section.get("mindate"), section.get("maxdate")
    cache_dir = cfg.raw_dir / "pubmed_xml"
    records: list[dict[str, Any]] = []

    with EutilsClient(cache_dir=cache_dir) as client:
        if sampling == "year_stratified":
            if mindate is None or maxdate is None:
                raise ValueError("year_stratified sampling needs pubmed.mindate and pubmed.maxdate")
            years = list(range(int(mindate), int(maxdate) + 1))
            per_year = max(1, retmax // len(years))
            log.info(
                "year-stratified sampling: %d years x %d records (target %d)",
                len(years), per_year, retmax,
            )
            for year in years:
                records.extend(
                    _fetch_window(client, query, per_year, year, year, batch_size)
                )
        elif sampling == "recent":
            records = _fetch_window(client, query, retmax, mindate, maxdate, batch_size)
        else:
            raise ValueError(f"unknown pubmed.sampling: {sampling!r} (use year_stratified or recent)")

    df = to_frame(records)
    log.info("parsed %d unique articles from %d records", len(df), len(records))
    return df


def filter_corpus(df: pd.DataFrame, min_abstract_chars: int = 200) -> pd.DataFrame:
    """Drop rows that cannot serve as evidence.

    An abstract shorter than ~200 characters is almost always a correction
    notice or a structured-abstract stub, which would only pollute retrieval.
    """
    before = len(df)
    kept = df[df["abstract"].str.len() >= min_abstract_chars].reset_index(drop=True)
    log.info("kept %d/%d articles with an abstract >= %d chars", len(kept), before, min_abstract_chars)
    return kept


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression="zstd")
    log.info("wrote %s (%d rows, %.1f MB)", path, len(df), path.stat().st_size / 1e6)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--limit", type=int, default=None, help="cap records (smoke test)")
    parser.add_argument("--batch-size", type=int, default=200, help="EFetch batch size (NCBI max 200 for XML)")
    parser.add_argument("--min-abstract-chars", type=int, default=200)
    parser.add_argument("--out", default=None, help="override output parquet path")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    df = fetch_corpus(cfg, limit=args.limit, batch_size=args.batch_size)
    df = filter_corpus(df, min_abstract_chars=args.min_abstract_chars)
    out = Path(args.out) if args.out else cfg.processed_dir / OUTPUT_NAME
    write_parquet(df, out)

    if not df.empty:
        years = df["year"].dropna()
        log.info(
            "corpus summary: %d articles, years %s-%s, %d distinct journals",
            len(df),
            int(years.min()) if len(years) else "?",
            int(years.max()) if len(years) else "?",
            df["journal"].nunique(),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
