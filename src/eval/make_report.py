"""Turn ``reports/retrieval_runs.csv`` into the README's ablation table.

    python -m src.eval.make_report

Writes ``reports/retrieval_ablation.md``. Confidence intervals are printed next
to Recall@10 on purpose: with 1,000 questions the 95% CI is roughly +/-1.6
points, so two configurations within a couple of points are not distinguishable
and the table should not imply otherwise.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR

log = logging.getLogger(__name__)

RUNS_CSV = REPORTS_DIR / "retrieval_runs.csv"
OUT_MD = REPORTS_DIR / "retrieval_ablation.md"

LABELS = {
    "bm25": "BM25 (sparse)",
    "bge-small": "BGE-small (dense, general)",
    "medcpt": "MedCPT (dense, PubMed-trained)",
}


def render(runs: pd.DataFrame) -> str:
    runs = runs.sort_values(["include_title", "recall@10"], ascending=[True, False])
    lines = [
        "# Retrieval ablation",
        "",
        f"PubMedQA `pqa_labeled`, {int(runs['n_queries'].iloc[0])} questions, "
        f"{int(runs['n_documents'].iloc[0]):,}-document evaluation index "
        "(1,000 gold abstracts + ELink neighbour distractors).",
        "",
        "Each question has exactly one gold document, so Recall@k is a hit rate "
        "and nDCG@k reduces to `1/log2(rank+1)`. nDCG and MRR are the columns "
        "that separate configurations which tie on Recall@10.",
        "",
    ]

    for include_title, group in runs.groupby("include_title"):
        heading = (
            "## Titles indexed (leaked — reference only)"
            if include_title
            else "## Titles excluded (headline results)"
        )
        lines += [heading, ""]
        if include_title:
            lines += [
                "PubMedQA questions are derived from article titles (median "
                "normalised similarity 1.00; 78% score >= 0.95), so indexing "
                "titles lets a lexical retriever match the gold abstract on the "
                "question string itself. These rows measure that leak, not "
                "retrieval quality.",
                "",
            ]
        lines += [
            "| Retriever | Recall@1 | Recall@10 (95% CI) | Recall@100 | nDCG@10 | MRR | Median rank | Index (s) | Search (ms/query) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in group.iterrows():
            lines.append(
                f"| {LABELS.get(r['retriever'], r['retriever'])} "
                f"| {r['recall@1']:.3f} "
                f"| **{r['recall@10']:.3f}** ({r['recall@10_ci_low']:.3f}–{r['recall@10_ci_high']:.3f}) "
                f"| {r['recall@100']:.3f} "
                f"| {r['ndcg@10']:.3f} "
                f"| {r['mrr']:.3f} "
                f"| {r['median_rank']:.0f} "
                f"| {r['index_seconds']:.0f} "
                f"| {1000 * r['search_seconds_per_query']:.1f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default=str(RUNS_CSV))
    parser.add_argument("--out", default=str(OUT_MD))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    path = Path(args.runs)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run src.eval.run_retrieval first")

    runs = pd.read_csv(path)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(runs))
    log.info("wrote %s (%d runs)", out, len(runs))
    print(render(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
