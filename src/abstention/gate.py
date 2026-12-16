"""The abstention gate: a calibrated answer/abstain classifier (plan 3.6).

Three things matter here beyond fitting a model.

**Calibration.** The gate's output is used as a *threshold*, so the number has
to mean what it says: at p=0.8, roughly 80% of those questions should really be
answerable. Raw logistic-regression probabilities are close but gradient
boosting's are not, so both are wrapped in ``CalibratedClassifierCV``
(``sigmoid`` = Platt, ``isotonic`` for the non-parametric fit).

**Grouped splitting.** Every question appears twice -- once answerable, once
unanswerable -- from the *same* retrieval run. Splitting those two rows across
train and test would let the model memorise the question, so splits are grouped
by ``pubid``.

**A gate belongs to one index.** ``top1`` is an absolute BM25 score, and BM25
scores are not comparable across collections -- IDF values, average document
length and whether titles are indexed all differ. A gate trained on the 39,461-
document evaluation index scored ``top1`` around 21 for answerable questions;
the same retriever over the application corpus scores 6-10, so the gate
abstained on *every* question including ones whose top hit was an exact title
match. ``trained_on`` records the provenance and ``EvidencePipeline`` refuses to
apply a gate to an index it was not fitted on, because the failure is otherwise
silent and looks like a working, very cautious system.

**Risk-coverage, not accuracy.** The operating threshold is chosen from the
risk-coverage curve: what fraction of questions get answered (coverage) and
what fraction of those answers are wrong (risk). A gate that answers everything
has coverage 1.0 and the base error rate; the useful question is how much risk
falls for each point of coverage given up.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.abstention.features import FEATURE_NAMES

log = logging.getLogger(__name__)


@dataclass
class GateMetrics:
    auroc: float
    auprc: float
    brier: float
    ece: float
    n_train: int
    n_test: int
    threshold: float = 0.5
    coverage_at_threshold: float = float("nan")
    risk_at_threshold: float = float("nan")
    per_fold_auroc: list[float] = field(default_factory=list)

    def as_row(self) -> dict[str, Any]:
        return {
            "auroc": round(self.auroc, 4),
            "auprc": round(self.auprc, 4),
            "brier": round(self.brier, 4),
            "ece": round(self.ece, 4),
            "threshold": round(self.threshold, 3),
            "coverage": round(self.coverage_at_threshold, 4),
            "risk": round(self.risk_at_threshold, 4),
            "n_train": self.n_train,
            "n_test": self.n_test,
        }


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Mean |accuracy - confidence| across equal-width probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if not mask.any():
            continue
        total += mask.mean() * abs(y_true[mask].mean() - p[mask].mean())
    return float(total)


def risk_coverage_curve(y_true: np.ndarray, p_answerable: np.ndarray) -> pd.DataFrame:
    """Coverage and risk at every threshold the scores actually produce.

    *Coverage* is the share of questions answered (p >= threshold). *Risk* is
    the share of answered questions that were in fact unanswerable -- i.e. the
    answers that should have been abstentions.
    """
    order = np.argsort(-p_answerable, kind="stable")
    labels = y_true[order]
    scores = p_answerable[order]

    answered = np.arange(1, len(labels) + 1)
    wrong = np.cumsum(labels == 0)
    rows = pd.DataFrame(
        {
            "threshold": scores,
            "coverage": answered / len(labels),
            "risk": wrong / answered,
            "n_answered": answered,
        }
    )
    # One row per distinct threshold, keeping the largest coverage for each.
    return rows.drop_duplicates(subset="threshold", keep="last").reset_index(drop=True)


def select_threshold(curve: pd.DataFrame, max_risk: float = 0.10) -> float:
    """Highest coverage whose risk stays within ``max_risk``.

    Picking the threshold from the curve -- rather than defaulting to 0.5 --
    is the point of calibrating: the operating point should be stated as a risk
    budget a clinician could agree to, not as an arbitrary probability.
    """
    feasible = curve[curve["risk"] <= max_risk]
    if feasible.empty:
        log.warning(
            "no threshold achieves risk <= %.2f (minimum observed risk is %.3f); "
            "falling back to the most conservative threshold",
            max_risk, float(curve["risk"].min()),
        )
        return float(curve["threshold"].max())
    return float(feasible.loc[feasible["coverage"].idxmax(), "threshold"])


class AbstentionGate:
    """Calibrated classifier over retrieval-score features."""

    def __init__(
        self,
        model: str = "logistic",
        calibration: str = "sigmoid",
        max_risk: float = 0.10,
        random_state: int = 0,
        trained_on: str | None = None,
    ) -> None:
        if model not in {"logistic", "gbdt"}:
            raise ValueError(f"unknown model {model!r} (use 'logistic' or 'gbdt')")
        if calibration not in {"sigmoid", "isotonic", "none"}:
            raise ValueError(f"unknown calibration {calibration!r}")
        self.model_name = model
        self.calibration = calibration
        self.max_risk = max_risk
        self.random_state = random_state
        # Which index's score distribution this gate was fitted to. See the
        # module docstring: applying it to another index silently breaks it.
        self.trained_on = trained_on
        self.pipeline = None
        self.threshold = 0.5
        self.curve: pd.DataFrame | None = None

    def _build(self):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.model_name == "logistic":
            base = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, random_state=self.random_state),
            )
        else:
            base = HistGradientBoostingClassifier(
                max_depth=3, max_iter=200, random_state=self.random_state
            )
        if self.calibration == "none":
            return base
        return CalibratedClassifierCV(base, method=self.calibration, cv=3)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "AbstentionGate":
        self.pipeline = self._build()
        self.pipeline.fit(X[FEATURE_NAMES].values, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("call fit() first")
        return self.pipeline.predict_proba(X[FEATURE_NAMES].values)[:, 1]

    def should_answer(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(X) >= self.threshold


def evaluate_gate(
    features: pd.DataFrame,
    model: str = "logistic",
    calibration: str = "sigmoid",
    max_risk: float = 0.10,
    n_splits: int = 5,
    random_state: int = 0,
) -> tuple[GateMetrics, pd.DataFrame, pd.DataFrame]:
    """Cross-validated, question-grouped evaluation.

    Returns ``(metrics, risk_coverage_curve, out_of_fold_predictions)``.
    """
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    X = features[FEATURE_NAMES]
    y = features["label"].to_numpy()
    groups = features["pubid"].to_numpy()

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(features), dtype=float)
    per_fold: list[float] = []

    for train_idx, test_idx in splitter.split(X, y, groups=groups):
        gate = AbstentionGate(
            model=model, calibration=calibration, random_state=random_state
        ).fit(X.iloc[train_idx], y[train_idx])
        predictions = gate.predict_proba(X.iloc[test_idx])
        oof[test_idx] = predictions
        per_fold.append(float(roc_auc_score(y[test_idx], predictions)))

    curve = risk_coverage_curve(y, oof)
    threshold = select_threshold(curve, max_risk=max_risk)
    at = curve.iloc[(curve["threshold"] - threshold).abs().idxmin()]

    metrics = GateMetrics(
        auroc=float(roc_auc_score(y, oof)),
        auprc=float(average_precision_score(y, oof)),
        brier=float(brier_score_loss(y, oof)),
        ece=expected_calibration_error(y, oof),
        n_train=int(len(features) * (n_splits - 1) / n_splits),
        n_test=len(features),
        threshold=threshold,
        coverage_at_threshold=float(at["coverage"]),
        risk_at_threshold=float(at["risk"]),
        per_fold_auroc=per_fold,
    )
    predictions_frame = features[["pubid", "condition", "label"]].copy()
    predictions_frame["p_answerable"] = oof
    return metrics, curve, predictions_frame
