"""Render the report figures (plan section 6: reports/).

    python3 -m src.eval.make_plots

Writes ``reports/risk_coverage.png`` and ``reports/retrieval_recall.png``.
Figures are generated from the CSVs the evaluation scripts already wrote, so
they never re-run a model.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR

log = logging.getLogger(__name__)


def plot_risk_coverage(out: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = sorted(REPORTS_DIR.glob("risk_coverage_*.csv"))
    if not curves:
        log.warning("no risk_coverage_*.csv found; run src.eval.run_abstention first")
        return None

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for path in curves:
        curve = pd.read_csv(path)
        label = path.stem.replace("risk_coverage_", "")
        ax.plot(curve["coverage"], curve["risk"], label=label, linewidth=1.8)

    # The base error rate: answering everything means half the questions were
    # unanswerable, since the benchmark is balanced by construction.
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1, label="answer everything (risk 0.50)")
    ax.axhline(0.10, color="crimson", linestyle="--", linewidth=1, label="10% risk budget")
    ax.set_xlabel("Coverage (share of questions answered)")
    ax.set_ylabel("Risk (share of answers that should have abstained)")
    ax.set_title("Abstention gate: risk vs coverage")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.6)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("wrote %s", out)
    return out


def plot_recall_at_k(out: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = REPORTS_DIR / "retrieval_runs.csv"
    if not path.exists():
        log.warning("no retrieval_runs.csv; run src.eval.run_retrieval first")
        return None
    runs = pd.read_csv(path)
    ks = [int(c.split("@")[1]) for c in runs.columns if c.startswith("recall@") and "ci" not in c]
    ks.sort()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, row in runs.iterrows():
        values = [row[f"recall@{k}"] for k in ks]
        style = "--" if row.get("include_title") else "-"
        ax.plot(ks, values, style, marker="o", markersize=4, label=row["run_id"])

    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("k")
    ax.set_ylabel("Recall@k")
    ax.set_title("Retrieval: Recall@k (dashed = titles indexed, i.e. leaked)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    log.info("wrote %s", out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s"
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    written = [
        plot_risk_coverage(REPORTS_DIR / "risk_coverage.png"),
        plot_recall_at_k(REPORTS_DIR / "retrieval_recall.png"),
    ]
    print("\n".join(str(p) for p in written if p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
