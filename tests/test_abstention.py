"""Tests for the abstention gate: features, risk-coverage, threshold choice."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.abstention.dataset import build_examples  # noqa: E402
from src.abstention.features import (  # noqa: E402
    DIAGNOSTIC_NAMES,
    FEATURE_NAMES,
    build_feature_frame,
    score_features,
)
from src.abstention.gate import (  # noqa: E402
    AbstentionGate,
    expected_calibration_error,
    risk_coverage_curve,
    select_threshold,
)


# --- the leak that was removed ---------------------------------------------
def test_candidate_depth_is_not_a_trained_feature():
    # depth_available alone scored AUROC 0.999 because the unanswerable
    # condition is *built* by removing documents. It must never be trained on.
    assert "depth_available" not in FEATURE_NAMES
    assert "depth_available" in DIAGNOSTIC_NAMES


def test_depth_is_still_computed_for_auditing():
    assert score_features([3.0, 2.0], depth_available=68)["depth_available"] == 68.0


# --- features ---------------------------------------------------------------
def test_margin_features_separate_a_clear_winner_from_a_plateau():
    clear = score_features([20.0, 10.0, 9.0, 8.0, 7.0])
    plateau = score_features([20.0, 19.8, 19.7, 19.6, 19.5])
    assert clear["top1"] == plateau["top1"], "same best score"
    assert clear["top1_minus_top2"] > plateau["top1_minus_top2"]
    assert plateau["n_within_90pct"] > clear["n_within_90pct"]


def test_empty_scores_give_zeroed_features_not_an_error():
    features = score_features([])
    assert set(features) == set(FEATURE_NAMES + DIAGNOSTIC_NAMES)
    assert all(v == 0.0 for v in features.values())


def test_short_lists_do_not_index_out_of_range():
    features = score_features([5.0])
    assert features["top1_minus_top2"] == 5.0
    assert features["top1_minus_top5"] == 5.0


def test_relative_thresholds_work_for_cosine_scale():
    # Cosines in [0, 1] must not collapse n_within_90pct to "everything".
    features = score_features([0.9, 0.5, 0.4, 0.3, 0.2])
    assert features["n_within_90pct"] == 1.0


def test_zero_top_score_does_not_divide_by_zero():
    assert score_features([0.0, 0.0, 0.0])["n_within_90pct"] >= 1.0


# --- dataset construction ---------------------------------------------------
def _run_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pubid": ["q1"],
            "question": ["does it work?"],
            "gold_doc_id": ["gold"],
            "top_doc_ids": [["gold", "nb1", "other1", "nb2", "other2"]],
            "top_scores": [[20.0, 18.0, 12.0, 11.0, 9.0]],
        }
    )


def test_unanswerable_row_strips_gold_and_neighbours():
    examples = build_examples(_run_frame(), {"q1": {"nb1", "nb2"}}, top_k=5)
    answerable = examples[examples.condition == "answerable"].iloc[0]
    unanswerable = examples[examples.condition == "unanswerable"].iloc[0]

    assert answerable["doc_ids"] == ["gold", "nb1", "other1", "nb2", "other2"]
    assert unanswerable["doc_ids"] == ["other1", "other2"]
    assert unanswerable["removed_from_top_k"] == 3
    assert unanswerable["gold_in_top_k"] is False or not unanswerable["gold_in_top_k"]


def test_every_question_yields_exactly_one_row_per_condition():
    examples = build_examples(_run_frame(), {}, top_k=5)
    assert sorted(examples["condition"]) == ["answerable", "unanswerable"]
    assert examples["label"].tolist() == [1, 0]


def test_question_with_no_neighbours_still_loses_the_gold_document():
    examples = build_examples(_run_frame(), {}, top_k=5)
    unanswerable = examples[examples.condition == "unanswerable"].iloc[0]
    assert "gold" not in unanswerable["doc_ids"]


# --- risk-coverage ----------------------------------------------------------
def test_risk_coverage_is_monotone_in_coverage_at_the_extremes():
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    curve = risk_coverage_curve(y, p)
    assert curve["coverage"].iloc[-1] == pytest.approx(1.0)
    # A perfect ranker has zero risk until the first negative is admitted.
    assert curve["risk"].iloc[0] == 0.0
    assert curve["risk"].iloc[-1] == pytest.approx(0.5)


def test_risk_at_full_coverage_is_the_base_error_rate():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.6, 0.6, 0.4, 0.4])
    curve = risk_coverage_curve(y, p)
    assert curve["risk"].iloc[-1] == pytest.approx(0.5)


def test_select_threshold_respects_the_risk_budget():
    y = np.array([1] * 8 + [0] * 2)
    p = np.array([0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.2, 0.1])
    curve = risk_coverage_curve(y, p)
    threshold = select_threshold(curve, max_risk=0.0)
    answered = p >= threshold
    assert y[answered].all(), "a zero-risk budget must admit no unanswerable questions"


def test_select_threshold_warns_and_falls_back_when_budget_is_impossible():
    y = np.array([0, 0, 1])
    p = np.array([0.9, 0.8, 0.1])
    curve = risk_coverage_curve(y, p)
    # Even answering one question carries risk 1.0 here.
    assert select_threshold(curve, max_risk=0.0) == pytest.approx(curve["threshold"].max())


# --- calibration -------------------------------------------------------------
def test_ece_is_zero_for_perfectly_calibrated_predictions():
    y = np.array([1, 0, 1, 0])
    p = np.array([1.0, 0.0, 1.0, 0.0])
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_ece_is_large_for_confidently_wrong_predictions():
    y = np.array([0, 0, 0, 0])
    p = np.array([1.0, 1.0, 1.0, 1.0])
    assert expected_calibration_error(y, p) == pytest.approx(1.0)


# --- gate --------------------------------------------------------------------
def _separable_features(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        answerable = i % 2 == 0
        base = 20.0 if answerable else 12.0
        scores = [base + rng.normal(0, 0.5) - j for j in range(10)]
        row = score_features(scores, depth_available=100 if answerable else 68)
        row["pubid"] = f"q{i // 2}"
        row["condition"] = "answerable" if answerable else "unanswerable"
        row["label"] = 1 if answerable else 0
        rows.append(row)
    return pd.DataFrame(rows)


def test_gate_learns_a_separable_signal():
    features = _separable_features()
    gate = AbstentionGate().fit(features, features["label"].to_numpy())
    probabilities = gate.predict_proba(features)
    assert probabilities[features["label"] == 1].mean() > probabilities[features["label"] == 0].mean()


def test_gate_rejects_unknown_model_and_calibration():
    with pytest.raises(ValueError):
        AbstentionGate(model="magic")
    with pytest.raises(ValueError):
        AbstentionGate(calibration="magic")


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        AbstentionGate().predict_proba(_separable_features())


def test_build_feature_frame_keeps_grouping_columns():
    examples = build_examples(_run_frame(), {"q1": {"nb1"}}, top_k=5)
    frame = build_feature_frame(examples)
    assert {"pubid", "condition", "label"} <= set(frame.columns)
    assert len(frame) == len(examples)
