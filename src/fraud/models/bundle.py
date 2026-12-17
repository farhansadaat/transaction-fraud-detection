"""Self-contained serving bundle: everything needed to score a raw transaction.

Saved layout (``artifacts/model/``)::

    model.txt          LightGBM booster (text format)
    calibrator.json    Platt scaling parameters (raw score -> probability)
    metadata.json      threshold, cost assumptions, feature names, MLflow run ID

The API and the MLflow pyfunc both load this one bundle and call the same
``build_features`` used in training, so the code path that was evaluated offline is exactly
the one that serves predictions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from fraud.evaluation.calibration import PlattCalibrator
from fraud.features.row import build_features


@dataclass(frozen=True)
class FeatureContribution:
    """One feature's contribution to a prediction (SHAP value, log-odds units)."""

    feature: str
    value: float
    contribution: float


@dataclass(frozen=True)
class Prediction:
    """Model output for one transaction."""

    fraud_probability: float
    decision: str  # "flag" or "approve"
    top_features: list[FeatureContribution]


@dataclass
class ModelBundle:
    """Booster + calibration + decision threshold."""

    booster: lgb.Booster
    calibrator: PlattCalibrator
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def raw_scores(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Uncalibrated model scores for an already-built feature matrix."""
        return np.asarray(self.booster.predict(X), dtype=np.float64)

    def predict_proba(self, raw: pd.DataFrame) -> NDArray[np.float64]:
        """Calibrated fraud probabilities for raw transactions."""
        return self.calibrator.transform(self.raw_scores(build_features(raw)))

    def predict(self, raw: pd.DataFrame, top_k: int = 5) -> list[Prediction]:
        """Probabilities, decisions, and the top-k features pushing each score.

        Contributions come from LightGBM's built-in TreeSHAP (``pred_contrib=True``): exact
        SHAP values in the model's raw log-odds space, computed without the ``shap`` package.
        Positive = pushed towards fraud.
        """
        X = build_features(raw)
        probs = self.calibrator.transform(self.raw_scores(X))
        contrib = np.asarray(self.booster.predict(X, pred_contrib=True))[:, :-1]  # drop bias
        values = X.to_numpy(dtype=np.float64)
        names = list(X.columns)
        out = []
        for i, p in enumerate(probs):
            order = np.argsort(-np.abs(contrib[i]))[:top_k]
            top = [
                FeatureContribution(names[j], float(values[i, j]), float(contrib[i, j]))
                for j in order
            ]
            out.append(Prediction(float(p), "flag" if p >= self.threshold else "approve", top))
        return out

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(directory / "model.txt"))
        (directory / "calibrator.json").write_text(json.dumps(self.calibrator.to_dict()))
        meta = {**self.metadata, "threshold": self.threshold}
        (directory / "metadata.json").write_text(json.dumps(meta, indent=2))
        return directory

    @classmethod
    def load(cls, directory: Path) -> ModelBundle:
        meta = json.loads((directory / "metadata.json").read_text())
        return cls(
            booster=lgb.Booster(model_file=str(directory / "model.txt")),
            calibrator=PlattCalibrator.from_dict(
                json.loads((directory / "calibrator.json").read_text())
            ),
            threshold=float(meta["threshold"]),
            metadata=meta,
        )
