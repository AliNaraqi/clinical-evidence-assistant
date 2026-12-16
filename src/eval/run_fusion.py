"""Fuse saved retrieval runs into a hybrid ranking and score it.

    python -m src.eval.run_fusion --runs bm25_notitle bge-small_notitle
    python -m src.eval.run_fusion --runs bm25_notitle medcpt_notitle --method score

Operates on the per-query files ``src.eval.run_retrieval`` already wrote, so a
hybrid configuration costs no encoding at all -- which is the point, given that
one dense pass over this index takes an hour on CPU.
"""

from __future__ import annotations

import argparse
import logging
import platform
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR, load_config
from src.eval.retrieval_metrics import bootstrap_ci, evaluate, gold_ranks
from src.eval.run_retrieval import KS, RUNS_CSV, RUNS_DIR

log = logging.getLogger(__name__)


def load_runs(names: list[str]) -> dict[str, pd.DataFrame]:
    runs: dict[str, pd.DataFrame] = {}
    for name in names:
        path = RUNS_DIR / f"{name}.parquet"
        if not path.exists():
            available = sorted(p.stem for p in RUNS_DIR.glob("*.parquet"))
            raise FileNotFoundError(
                f"{path} not found. Available runs: {available or '(none)'}"
            )
        runs[name] = pd.read_parquet(path)
    return runs


def check_aligned(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every run must cover the same questions in the same order."""
    reference_name, reference = next(iter(runs.items()))
    for name, df in runs.items():
        if len(df) != len(reference):
            raise ValueError(
                f"run {name!r} has {len(df)} queries but {reference_name!r} has {len(reference)}"
            )
        if not (df["pubid"].values == reference["pubid"].values).all():
            raise ValueError(f"run {name!r} covers different questions than {reference_name!r}")
    return reference


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--runs", nargs="+", required=True, help="run ids under reports/runs/")
    parser.add_argument("--method", choices=["rrf", "score"], default="rrf")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--depth", type=int, default=None, help="truncate each run before fusing")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--note", default="")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    load_config(args.config)  # validates the domain/paths exist

    from src.retrieval.fusion import normalised_score_fusion, reciprocal_rank_fusion

    runs = load_runs(args.runs)
    reference = check_aligned(runs)
    depth = args.depth

    ranked = {
        name: [list(r)[:depth] if depth else list(r) for r in df["top_doc_ids"]]
        for name, df in runs.items()
    }

    if args.method == "rrf":
        fused = reciprocal_rank_fusion(ranked, k=args.rrf_k, top_k=args.top_k)
    else:
        scores = {
            name: [list(s)[:depth] if depth else list(s) for s in df["top_scores"]]
            for name, df in runs.items()
        }
        fused = normalised_score_fusion(ranked, scores, top_k=args.top_k)

    gold = reference["gold_doc_id"].tolist()
    metrics = evaluate(fused, gold, ks=KS)
    lo, hi = bootstrap_ci(fused, gold, k=10)

    run_id = args.run_id or f"hybrid-{args.method}_{'+'.join(sorted(args.runs))}"
    row = {
        "run_id": run_id,
        "retriever": f"hybrid-{args.method}",
        "include_title": bool(runs[args.runs[0]].get("include_title", pd.Series([False])).iloc[0])
        if "include_title" in runs[args.runs[0]]
        else ("title" in args.runs[0]),
        "n_documents": int(pd.read_csv(RUNS_CSV)["n_documents"].max()) if RUNS_CSV.exists() else 0,
        **metrics.as_row(),
        "recall@10_ci_low": round(lo, 4),
        "recall@10_ci_high": round(hi, 4),
        "index_seconds": 0.0,
        "search_seconds_per_query": 0.0,
        "note": args.note or f"fused {', '.join(args.runs)}",
        "platform": f"{platform.system()} {platform.machine()}",
    }

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "pubid": reference["pubid"],
            "question": reference["question"],
            "gold_doc_id": gold,
            "gold_rank": gold_ranks(fused, gold),
            "top_doc_ids": fused,
        }
    ).to_parquet(RUNS_DIR / f"{run_id}.parquet", index=False)

    existing = pd.read_csv(RUNS_CSV) if RUNS_CSV.exists() else pd.DataFrame()
    combined = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    combined.drop_duplicates(subset="run_id", keep="last").to_csv(RUNS_CSV, index=False)

    print(
        f"\n{run_id}: Recall@10={metrics.recall_at[10]:.3f} [{lo:.3f}-{hi:.3f}]  "
        f"nDCG@10={metrics.ndcg_at[10]:.3f}  MRR={metrics.mrr:.3f}  "
        f"median_rank={metrics.median_rank}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
