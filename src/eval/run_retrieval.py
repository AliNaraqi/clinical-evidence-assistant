"""Run one retrieval configuration over PubMedQA and score it.

    python -m src.eval.run_retrieval --retriever bm25
    python -m src.eval.run_retrieval --retriever bge-small
    python -m src.eval.run_retrieval --retriever medcpt
    python -m src.eval.run_retrieval --retriever bm25 --include-title   # leak check

Each run appends a row to ``reports/retrieval_runs.csv`` and writes the full
per-query ranks to ``reports/runs/<run_id>.parquet`` so later weeks (abstention
features, error analysis) can reuse them without re-running retrieval.

Document embeddings are cached under ``data/interim/<domain>/embeddings`` keyed
by encoder and title setting -- encoding 39k abstracts with MedCPT costs about
an hour on CPU and must not be repeated per experiment.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, REPORTS_DIR, Config, load_config
from src.eval.retrieval_metrics import bootstrap_ci, evaluate, gold_ranks
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.corpus import load_collection, load_questions
from src.retrieval.dense import DenseRetriever, build_encoder

log = logging.getLogger(__name__)

RUNS_CSV = REPORTS_DIR / "retrieval_runs.csv"
RUNS_DIR = REPORTS_DIR / "runs"
KS = (1, 5, 10, 20, 50, 100)


def _embedding_cache(cfg: Config, encoder_name: str, include_title: bool) -> Path:
    suffix = "with_title" if include_title else "no_title"
    return cfg.interim_dir / "embeddings" / f"{encoder_name}_{suffix}.npy"


def build_retriever(
    cfg: Config, name: str, collection, batch_size: int, max_length: int
):
    """Construct and index a retriever, reusing cached embeddings when present."""
    if name == "bm25":
        return BM25Retriever().build(collection)

    kwargs = {"max_length": max_length} if name == "medcpt" else {"max_length": max_length}
    encoder = build_encoder(name, **kwargs)
    retriever = DenseRetriever(encoder)

    cache = _embedding_cache(cfg, name, collection.include_title)
    if cache.exists():
        import faiss

        vectors = np.load(cache)
        if len(vectors) != len(collection):
            raise ValueError(
                f"{cache} holds {len(vectors)} vectors for a {len(collection)}-document "
                "collection -- delete it and rebuild"
            )
        retriever._doc_ids = collection.doc_ids
        retriever._index = faiss.IndexFlatIP(vectors.shape[1])
        retriever._index.add(vectors)
        log.info("reused cached embeddings from %s", cache)
        return retriever

    retriever.build(collection, batch_size=batch_size)
    cache.parent.mkdir(parents=True, exist_ok=True)
    vectors = retriever._index.reconstruct_n(0, retriever._index.ntotal)
    np.save(cache, vectors)
    log.info("cached embeddings to %s", cache)
    return retriever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--retriever", required=True, choices=["bm25", "bge-small", "medcpt"])
    parser.add_argument(
        "--include-title",
        action="store_true",
        help="index article titles too -- quantifies the PubMedQA title leak",
    )
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None, help="cap questions (smoke test)")
    parser.add_argument("--note", default="", help="free-text label for the run")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    collection = load_collection(cfg, "eval", include_title=args.include_title)
    questions = load_questions(cfg)
    if args.limit:
        questions = questions.head(args.limit)

    run_id = f"{args.retriever}_{'title' if args.include_title else 'notitle'}"
    log.info("run %s: %d questions over %d documents", run_id, len(questions), len(collection))

    t0 = time.time()
    retriever = build_retriever(cfg, args.retriever, collection, args.batch_size, args.max_length)
    index_seconds = time.time() - t0

    queries = questions["question"].tolist()
    t0 = time.time()
    ids, scores = retriever.search(queries, top_k=args.top_k)
    search_seconds = time.time() - t0

    gold = questions["gold_doc_id"].tolist()
    retrieved = [list(row) for row in ids]
    metrics = evaluate(retrieved, gold, ks=KS)
    lo, hi = bootstrap_ci(retrieved, gold, k=10)
    ranks = gold_ranks(retrieved, gold)

    row = {
        "run_id": run_id,
        "retriever": args.retriever,
        "include_title": args.include_title,
        "n_documents": len(collection),
        **metrics.as_row(),
        "recall@10_ci_low": round(lo, 4),
        "recall@10_ci_high": round(hi, 4),
        "index_seconds": round(index_seconds, 1),
        "search_seconds_per_query": round(search_seconds / max(1, len(queries)), 4),
        "note": args.note,
        "platform": f"{platform.system()} {platform.machine()}",
    }

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "pubid": questions["pubid"].tolist(),
            "question": queries,
            "gold_doc_id": gold,
            "gold_rank": ranks,
            # Full retrieved depth, not a preview: reciprocal-rank fusion and
            # the week-3 reranker both consume these files instead of re-running
            # retrieval, and truncating here would silently cap fusion depth.
            "top_doc_ids": [list(r) for r in ids],
            "top_scores": [list(map(float, s)) for s in scores],
        }
    ).to_parquet(RUNS_DIR / f"{run_id}.parquet", index=False)

    existing = pd.read_csv(RUNS_CSV) if RUNS_CSV.exists() else pd.DataFrame()
    combined = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    combined = combined.drop_duplicates(subset="run_id", keep="last")
    RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(RUNS_CSV, index=False)

    log.info("RESULT %s", json.dumps({k: v for k, v in row.items() if k != "platform"}))
    print(
        f"\n{run_id}: Recall@10={metrics.recall_at[10]:.3f} "
        f"[{lo:.3f}-{hi:.3f}]  nDCG@10={metrics.ndcg_at[10]:.3f}  "
        f"MRR={metrics.mrr:.3f}  median_rank={metrics.median_rank}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
