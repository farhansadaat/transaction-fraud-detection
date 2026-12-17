"""Tests for metrics, cost-based thresholding, and calibration."""

import numpy as np
import pytest

from fraud.config import CostConfig
from fraud.evaluation.calibration import PlattCalibrator, expected_calibration_error
from fraud.evaluation.metrics import (
    bootstrap_ci,
    ranking_metrics,
    threshold_for_recall,
    threshold_metrics,
)
from fraud.evaluation.threshold import baseline_costs, cost_curve, total_cost

COST = CostConfig(chargeback_fee=20.0, false_positive_cost=5.0)


def test_threshold_metrics_counts() -> None:
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.0])
    m = threshold_metrics(y, p, 0.5)
    assert (m.tp, m.fp, m.fn, m.tn) == (1, 1, 1, 2)
    assert m.precision == 0.5
    assert m.recall == 0.5
    assert m.alert_rate == pytest.approx(0.4)


def test_ranking_metrics_perfect_model() -> None:
    y = np.array([0, 0, 1, 1])
    m = ranking_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["fraud_rate"] == 0.5


def test_threshold_for_recall_hits_target() -> None:
    y = np.array([1, 1, 1, 1, 0])
    p = np.array([0.9, 0.7, 0.4, 0.2, 0.5])
    t = threshold_for_recall(y, p, 0.5)
    assert t == 0.7
    assert threshold_metrics(y, p, t).recall == 0.5


def test_total_cost_hand_computed() -> None:
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.1])
    amt = np.array([100.0, 50.0, 30.0, 10.0])
    # Missed the $50 fraud (50 + 20 fee) and one false alarm (5).
    assert total_cost(y, p, amt, 0.5, COST) == 75.0
    assert baseline_costs(y, amt, COST) == {"approve_all": 190.0, "block_all": 10.0}


def test_cost_curve_prefers_catching_expensive_fraud() -> None:
    y = np.array([1, 0, 0, 0])
    p = np.array([0.3, 0.2, 0.6, 0.7])  # the fraud ranks below two legit transactions
    amt = np.array([1_000.0, 10.0, 10.0, 10.0])
    curve = cost_curve(y, p, amt, COST, thresholds=[0.25, 0.5, 0.9])
    # Catching a $1,000 fraud is worth two $5 false alarms.
    assert curve.best_threshold == 0.25
    assert curve.best_cost == 10.0


def test_platt_calibration_fixes_inflated_scores_and_roundtrips() -> None:
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.0005, 0.05, size=50_000)
    y = (rng.random(50_000) < true_p).astype(int)
    inflated = 1 / (1 + np.exp(-(np.log(true_p / (1 - true_p)) + 3)))  # like class weighting
    cal = PlattCalibrator().fit(inflated, y)
    fixed = cal.transform(inflated)
    assert expected_calibration_error(y, fixed) < expected_calibration_error(y, inflated) / 5
    assert cal.a == pytest.approx(1.0, abs=0.2)  # recovers the shift: slope ~1, intercept ~-3
    assert cal.b == pytest.approx(-3.0, abs=0.6)
    restored = PlattCalibrator.from_dict(cal.to_dict())
    np.testing.assert_allclose(restored.transform(inflated), fixed)


def test_bootstrap_ci_brackets_point_estimate() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(2_000) < 0.1).astype(int)
    p = np.clip(y * 0.3 + rng.random(2_000) * 0.7, 0, 1)
    point = ranking_metrics(y, p)["pr_auc"]
    lo, hi = bootstrap_ci(y, p, lambda a, b: ranking_metrics(a, b)["pr_auc"], n_boot=200)
    assert lo < point < hi
