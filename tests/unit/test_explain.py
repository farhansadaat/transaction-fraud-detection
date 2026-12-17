"""Tests for SHAP explanations."""

import numpy as np

from fraud.explain.shap_report import global_importance, shap_values, write_report
from fraud.features.pipeline import add_stateless_and_history_features
from fraud.models.bundle import ModelBundle
from tests.conftest import TrainedModel, make_synthetic_transactions


def test_shap_values_sum_to_model_raw_score(trained: TrainedModel) -> None:
    """SHAP's defining property: base value + contributions = raw (log-odds) prediction."""
    bundle = ModelBundle.load(trained.model_dir)
    feats = add_stateless_and_history_features(make_synthetic_transactions(n=300, seed=3))
    X = bundle.pipeline.transform(feats)
    values, base = shap_values(bundle, X)
    raw = bundle.booster.predict(X, raw_score=True)
    np.testing.assert_allclose(base + values.sum(axis=1), raw, rtol=1e-6, atol=1e-6)


def test_global_importance_is_sorted() -> None:
    values = np.array([[0.1, -2.0], [0.3, 1.0]])
    imp = global_importance(values, ["a", "b"])
    assert imp["feature"].tolist() == ["b", "a"]
    assert imp["mean_abs_shap"].tolist() == [1.5, 0.2]


def test_write_report_creates_outputs(trained: TrainedModel) -> None:
    bundle = ModelBundle.load(trained.model_dir)
    df = make_synthetic_transactions(n=300, seed=4)
    X = bundle.pipeline.transform(add_stateless_and_history_features(df))
    out = trained.cfg.paths.reports_dir
    paths = write_report(bundle, X, df["isFraud"], out, out / "figures")
    assert all(p.exists() for p in paths.values())
