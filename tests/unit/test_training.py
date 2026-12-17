"""End-to-end training smoke test on synthetic data, plus model loading and prediction."""

from pathlib import Path

import mlflow
import pandas as pd
import pytest

from fraud.config import Config, load_config
from fraud.features.schema import CATEGORICAL_COLS, RAW_INPUT_COLS
from fraud.models.bundle import ModelBundle
from fraud.models.gbm import undersample
from fraud.models.registry import CHAMPION_ALIAS
from fraud.models.train import run_training
from tests.conftest import make_synthetic_transactions


def _tmp_config(tmp_path: Path) -> Config:
    cfg = load_config()
    paths = cfg.paths.model_copy(
        update={
            "artifacts_dir": tmp_path / "artifacts",
            "reports_dir": tmp_path / "reports",
            "figures_dir": tmp_path / "reports" / "figures",
        }
    )
    models = cfg.models.model_copy(update={"lgbm_max_rounds": 50, "lgbm_early_stopping_rounds": 10})
    mlf = cfg.mlflow.model_copy(update={"tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}"})
    return cfg.model_copy(update={"paths": paths, "models": models, "mlflow": mlf})


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Config, dict[str, object]]:
    tmp = tmp_path_factory.mktemp("train")
    cfg = _tmp_config(tmp)
    summary = run_training(make_synthetic_transactions(n=4_000, seed=1), cfg, register=True)
    return cfg, summary


def test_training_writes_reports_figures_and_bundle(
    trained: tuple[Config, dict[str, object]],
) -> None:
    cfg, summary = trained
    assert summary["selected_model"] in {"lgbm_none", "lgbm_class_weight", "lgbm_undersample"}
    assert (cfg.paths.reports_dir / "results.md").read_text().startswith("# Results")
    for fig in ("pr_curves", "roc_curves", "calibration", "confusion_matrix", "cost_curve"):
        assert (cfg.paths.figures_dir / f"{fig}.png").exists()
    assert (cfg.paths.artifacts_dir / "model" / "model.txt").exists()


def test_saved_model_loads_and_predicts(trained: tuple[Config, dict[str, object]]) -> None:
    cfg, _ = trained
    bundle = ModelBundle.load(cfg.paths.artifacts_dir / "model")
    raw = make_synthetic_transactions(n=5, seed=99)[list(RAW_INPUT_COLS)]
    preds = bundle.predict(raw, top_k=3)
    assert len(preds) == 5
    for p in preds:
        assert 0.0 <= p.fraud_probability <= 1.0
        assert p.decision == ("flag" if p.fraud_probability >= bundle.threshold else "approve")
        assert len(p.top_features) == 3
        assert p.top_features[0].feature in bundle.pipeline.feature_names


def test_registered_champion_model_predicts(trained: tuple[Config, dict[str, object]]) -> None:
    cfg, _ = trained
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
