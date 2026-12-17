"""SHAP explanations: global feature importance and per-prediction breakdowns.

SHAP values split a prediction (in log-odds) into additive per-feature contributions:
``base_value + sum(shap_values) = model raw score``. Averaging |SHAP| over many rows gives
global importance that, unlike LightGBM's split counts, reflects actual impact on
predictions and has a direction.

Values come from LightGBM's built-in exact TreeSHAP (``pred_contrib=True``), the same call
the API uses, so offline and online explanations agree. The ``shap`` package is used only
for its plots.

Usage:
    python -m fraud.explain.shap_report     # or: make explain
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from numpy.typing import NDArray

from fraud.config import load_config
from fraud.data.load import load_transactions
from fraud.data.split import time_split
from fraud.features.pipeline import add_stateless_and_history_features
from fraud.features.schema import ID_COL, RAW_INPUT_COLS, TARGET_COL, TIME_COL
from fraud.models.bundle import ModelBundle


def shap_values(bundle: ModelBundle, X: pd.DataFrame) -> tuple[NDArray[np.float64], float]:
    """Exact TreeSHAP values (n_rows x n_features) and the base value, in log-odds."""
    contrib = np.asarray(bundle.booster.predict(X, pred_contrib=True), dtype=np.float64)
    return contrib[:, :-1], float(contrib[0, -1])


def global_importance(values: NDArray[np.float64], names: list[str]) -> pd.DataFrame:
    """Mean |SHAP| per feature, sorted descending."""
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
    return imp.sort_values("mean_abs_shap", ascending=False, ignore_index=True)


def _explanation(values: NDArray[np.float64], base: float, X: pd.DataFrame) -> shap.Explanation:
    # shap's plots need numeric data; show categoricals by their integer code.
    data = X.apply(lambda s: s.cat.codes if isinstance(s.dtype, pd.CategoricalDtype) else s)
    return shap.Explanation(
        values=values,
        base_values=np.full(len(X), base),
        data=data.to_numpy(dtype=float),
        feature_names=list(X.columns),
    )


def write_report(
    bundle: ModelBundle,
    X: pd.DataFrame,
    y: pd.Series,
    out_dir: Path,
    figures_dir: Path,
    max_display: int = 20,
) -> dict[str, Path]:
    """Compute SHAP on ``X`` and write importance CSV, plots, and example explanations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    values, base = shap_values(bundle, X)
    expl = _explanation(values, base, X)
    paths: dict[str, Path] = {}

    imp = global_importance(values, list(X.columns))
    paths["importance_csv"] = out_dir / "shap_importance.csv"
    imp.to_csv(paths["importance_csv"], index=False)

    plt.figure()
    shap.plots.bar(expl, max_display=max_display, show=False)
    plt.title("Global importance: mean |SHAP| (log-odds), test sample")
    paths["bar"] = figures_dir / "shap_importance_bar.png"
    plt.savefig(paths["bar"], bbox_inches="tight", dpi=150)
    plt.close("all")

    plt.figure()
    shap.plots.beeswarm(expl, max_display=max_display, show=False)
    plt.title("SHAP value per transaction (color = feature value)")
    paths["beeswarm"] = figures_dir / "shap_beeswarm.png"
    plt.savefig(paths["beeswarm"], bbox_inches="tight", dpi=150)
    plt.close("all")

    # Per-prediction: the highest-scored actual fraud in the sample.
    probs = bundle.calibrator.transform(np.asarray(bundle.booster.predict(X), dtype=float))
    fraud_pos = np.flatnonzero(y.to_numpy() == 1)
    i = int(fraud_pos[np.argmax(probs[fraud_pos])]) if fraud_pos.size else int(np.argmax(probs))
    plt.figure()
    shap.plots.waterfall(expl[i], max_display=12, show=False)
    plt.title(f"Why this transaction was scored p(fraud)={probs[i]:.3f}")
    paths["waterfall"] = figures_dir / "shap_waterfall_example.png"
    plt.savefig(paths["waterfall"], bbox_inches="tight", dpi=150)
    plt.close("all")
    return paths


def main(sample_size: int = 20_000) -> None:
    """Explain the trained bundle on a random sample of the test split."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    cfg = load_config()
    bundle = ModelBundle.load(cfg.paths.artifacts_dir / "model")
    df = load_transactions(cfg.paths.processed_dir, [ID_COL, TARGET_COL, *RAW_INPUT_COLS])
    feats = add_stateless_and_history_features(df)
    test = time_split(feats, TIME_COL, cfg.split.train_frac, cfg.split.valid_frac).test
    test = test.sample(n=min(sample_size, len(test)), random_state=cfg.seed)
    X = bundle.pipeline.transform(test)

    paths = write_report(bundle, X, test[TARGET_COL], cfg.paths.reports_dir, cfg.paths.figures_dir)
    top = pd.read_csv(paths["importance_csv"]).head(10)
    print("Top 10 features by mean |SHAP| (test sample):")
    print(top.to_string(index=False))

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    with mlflow.start_run(run_id=bundle.metadata["mlflow_run_id"]):
        for p in paths.values():
            mlflow.log_artifact(str(p), artifact_path="explain")
        mlflow.log_dict(json.loads(top.to_json(orient="records")), "explain/top10_features.json")


if __name__ == "__main__":
    main()
