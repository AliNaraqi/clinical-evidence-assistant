"""Train and evaluate the abstention gate; write the risk-coverage report.

    python -m src.eval.run_abstention --run bm25_notitle
    python -m src.eval.run_abstention --run bm25_notitle --model gbdt --calibration isotonic

Writes ``reports/abstention_runs.csv``, ``reports/risk_coverage_<run>.csv`` and
a Markdown summary at ``reports/abstention.md``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.abstention.dataset import build_from_run
from src.abstention.features import FEATURE_NAMES, build_feature_frame
from src.abstention.gate import evaluate_gate
from src.config import REPORTS_DIR, load_config
from src.eval.run_retrieval import RUNS_DIR

log = logging.getLogger(__name__)

RUNS_CSV = REPORTS_DIR / "abstention_runs.csv"
SUMMARY_MD = REPORTS_DIR / "abstention.md"


def render(runs: pd.DataFrame, curves: dict[str, pd.DataFrame]) -> str:
    lines = [
        "# Abstention gate",
        "",
        "A calibrated classifier over retrieval-score features decides whether to "
        "answer at all. The benchmark is the plan's answerable / unanswerable "
        "split: each question appears twice, once with its gold abstract in the "
        "index and once with the gold abstract **and its ELink neighbours** "
        "removed, where the correct behaviour is to abstain.",
        "",
        "Splits are grouped by question, so the answerable and unanswerable rows "
        "for the same question never land on opposite sides of a fold.",
        "",
        "| Run | Model | Calibration | AUROC | AUPRC | Brier | ECE | Threshold | Coverage | Risk |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in runs.iterrows():
        lines.append(
            f"| {r['run']} | {r['model']} | {r['calibration']} | **{r['auroc']:.3f}** "
            f"| {r['auprc']:.3f} | {r['brier']:.3f} | {r['ece']:.3f} "
            f"| {r['threshold']:.2f} | {r['coverage']:.3f} | {r['risk']:.3f} |"
        )
    lines += [
        "",
        "`Coverage` is the share of questions answered at the selected threshold; "
        "`risk` is the share of those answers that should have been abstentions. "
        "The threshold is chosen as the highest coverage keeping risk within the "
        "budget, not fixed at 0.5.",
        "",
        "## Risk-coverage",
        "",
    ]
    for name, curve in curves.items():
        lines += [f"### {name}", "", "| Coverage | Risk | Threshold |", "|---|---|---|"]
        for target in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            subset = curve[curve["coverage"] <= target]
            if subset.empty:
                continue
            row = subset.iloc[-1]
            lines.append(
                f"| {row['coverage']:.2f} | {row['risk']:.3f} | {row['threshold']:.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--run", default="bm25_notitle", help="first-stage run id (needs scores)")
    parser.add_argument("--model", choices=["logistic", "gbdt"], default="logistic")
    parser.add_argument("--calibration", choices=["sigmoid", "isotonic", "none"], default="sigmoid")
    parser.add_argument("--max-risk", type=float, default=0.10)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)

    examples = build_from_run(cfg, RUNS_DIR / f"{args.run}.parquet", top_k=args.top_k)
    features = build_feature_frame(examples)
    metrics, curve, predictions = evaluate_gate(
        features,
        model=args.model,
        calibration=args.calibration,
        max_risk=args.max_risk,
        n_splits=args.folds,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.run}_{args.model}_{args.calibration}"
    curve.to_csv(REPORTS_DIR / f"risk_coverage_{tag}.csv", index=False)
    predictions.to_parquet(REPORTS_DIR / f"abstention_preds_{tag}.parquet", index=False)

    row = {
        "run": args.run,
        "model": args.model,
        "calibration": args.calibration,
        "features": len(FEATURE_NAMES),
        **metrics.as_row(),
    }
    existing = pd.read_csv(RUNS_CSV) if RUNS_CSV.exists() else pd.DataFrame()
    combined = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    combined = combined.drop_duplicates(subset=["run", "model", "calibration"], keep="last")
    combined.to_csv(RUNS_CSV, index=False)

    curves = {}
    for _, r in combined.iterrows():
        path = REPORTS_DIR / f"risk_coverage_{r['run']}_{r['model']}_{r['calibration']}.csv"
        if path.exists():
            curves[f"{r['run']} / {r['model']} / {r['calibration']}"] = pd.read_csv(path)
    SUMMARY_MD.write_text(render(combined, curves))

    print(
        f"\n{tag}: AUROC={metrics.auroc:.3f} AUPRC={metrics.auprc:.3f} "
        f"Brier={metrics.brier:.3f} ECE={metrics.ece:.3f}\n"
        f"  threshold={metrics.threshold:.3f} -> coverage={metrics.coverage_at_threshold:.3f}, "
        f"risk={metrics.risk_at_threshold:.3f}\n"
        f"  per-fold AUROC: {[round(a, 3) for a in metrics.per_fold_auroc]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
