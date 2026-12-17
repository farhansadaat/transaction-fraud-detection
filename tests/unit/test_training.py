"""End-to-end training smoke test on synthetic data, plus model loading and prediction."""

import mlflow
import pandas as pd

from fraud.features.schema import CATEGORICAL_COLS, RAW_INPUT_COLS
from fraud.models.bundle import ModelBundle
from fraud.models.gbm import undersample
from fraud.models.registry import CHAMPION_ALIAS
from tests.conftest import TrainedModel, make_synthetic_transactions


def test_training_writes_reports_figures_and_bundle(trained: TrainedModel) -> None:
    paths = trained.cfg.paths
    assert trained.summary["selected_model"] in {
        "lgbm_none",
        "lgbm_class_weight",
        "lgbm_undersample",
    }
    assert (paths.reports_dir / "results.md").read_text().startswith("# Results")
    for fig in ("pr_curves", "roc_curves", "calibration", "confusion_matrix", "cost_curve"):
        assert (paths.figures_dir / f"{fig}.png").exists()
    assert (trained.model_dir / "model.txt").exists()


def test_saved_model_loads_and_predicts(trained: TrainedModel) -> None:
    bundle = ModelBundle.load(trained.model_dir)
    raw = make_synthetic_transactions(n=5, seed=99)[list(RAW_INPUT_COLS)]
    preds = bundle.predict(raw, top_k=3)
    assert len(preds) == 5
    for p in preds:
        assert 0.0 <= p.fraud_probability <= 1.0
        assert p.decision == ("flag" if p.fraud_probability >= bundle.threshold else "approve")
        assert len(p.top_features) == 3
        assert p.top_features[0].feature in bundle.pipeline.feature_names


def test_registered_champion_model_predicts(trained: TrainedModel) -> None:
    cfg = trained.cfg
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    model = mlflow.pyfunc.load_model(f"models:/{cfg.mlflow.registered_model_name}@{CHAMPION_ALIAS}")
    raw = make_synthetic_transactions(n=4, seed=7)[list(RAW_INPUT_COLS)]
    numeric = [c for c in raw.columns if c not in CATEGORICAL_COLS]
    out = model.predict(raw.astype(dict.fromkeys(numeric, "float64")))
    assert list(out.columns) == ["fraud_probability", "decision"]
    assert len(out) == 4


def test_undersample_keeps_all_positives() -> None:
    X = pd.DataFrame({"a": range(100)})
    y = pd.Series([1] * 5 + [0] * 95)
    _, ys = undersample(X, y, neg_per_pos=3, seed=0)
    assert int(ys.sum()) == 5
    assert len(ys) == 20
