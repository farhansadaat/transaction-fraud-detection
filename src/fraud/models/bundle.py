"""Self-contained serving bundle: everything needed to score a raw transaction.

Saved layout (``artifacts/model/``)::

    model.txt              LightGBM booster (text format, version-control friendly)
    features.json          fitted FeaturePipeline (vocabularies, frequencies)
    calibrator.json        isotonic score -> probability mapping
    entity_<name>.parquet  per-entity history snapshot for point-in-time aggregates
    metadata.json          threshold, cost assumptions, metrics, data time range

The API and the MLflow pyfunc both load this one bundle, so the code path that was
evaluated offline is exactly the one that serves predictions.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from fraud.evaluation.calibration import IsotonicCalibrator
from fraud.features.aggregates import ENTITY_COLS, EntityStateStore
from fraud.features.pipeline import FeaturePipeline
from fraud.features.row import add_row_features


@dataclass(frozen=True)
class FeatureContribution:
    """One feature's contribution to a prediction (SHAP value, log-odds units)."""

    feature: str
    value: str | float | None
    contribution: float


@dataclass(frozen=True)
class Prediction:
    """Model output for one transaction."""

    fraud_probability: float
    decision: str  # "flag" or "approve"
    top_features: list[FeatureContribution]


@dataclass
class ModelBundle:
    """Booster + fitted preprocessing + calibration + decision threshold."""

    booster: lgb.Booster
    pipeline: FeaturePipeline
    calibrator: IsotonicCalibrator
    store: EntityStateStore
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)

    # --- scoring -------------------------------------------------------------------

    def build_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Raw transactions -> model matrix, using the history snapshot for aggregates."""
        rows = add_row_features(raw.reset_index(drop=True))
        aggs = pd.DataFrame([self.store.features_for(r) for _, r in rows.iterrows()])
        return self.pipeline.transform(pd.concat([rows, aggs], axis=1))

    def predict_proba(self, raw: pd.DataFrame) -> NDArray[np.float64]:
        """Calibrated fraud probabilities for raw transactions."""
        return self.calibrator.transform(self._raw_scores(self.build_features(raw)))

    def _raw_scores(self, X: pd.DataFrame) -> NDArray[np.float64]:
        return np.asarray(self.booster.predict(X), dtype=np.float64)

    def predict(self, raw: pd.DataFrame, top_k: int = 5) -> list[Prediction]:
        """Probabilities, decisions, and the top-k features pushing each score.

        Contributions come from LightGBM's built-in TreeSHAP (``pred_contrib=True``): exact
        SHAP values in the model's raw log-odds space, computed without the ``shap`` package.
        Positive = pushed towards fraud.
        """
        X = self.build_features(raw)
        probs = self.calibrator.transform(self._raw_scores(X))
        contrib = np.asarray(self.booster.predict(X, pred_contrib=True))[:, :-1]  # drop bias
        names = list(X.columns)
        out = []
        for i, p in enumerate(probs):
            order = np.argsort(-np.abs(contrib[i]))[:top_k]
            top = [
                FeatureContribution(names[j], _jsonable(X.iloc[i, j]), float(contrib[i, j]))
                for j in order
            ]
            decision = "flag" if p >= self.threshold else "approve"
            out.append(Prediction(float(p), decision, top))
        return out

    # --- persistence ---------------------------------------------------------------

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(directory / "model.txt"))
        self.pipeline.save(directory / "features.json")
        (directory / "calibrator.json").write_text(json.dumps(self.calibrator.to_dict()))
        for entity in ENTITY_COLS:
            self.store.to_frame(entity).to_parquet(directory / f"entity_{entity}.parquet")
        meta = {**self.metadata, "threshold": self.threshold}
        (directory / "metadata.json").write_text(json.dumps(meta, indent=2))
        return directory

    @classmethod
    def load(cls, directory: Path) -> ModelBundle:
        meta = json.loads((directory / "metadata.json").read_text())
        frames = {e: pd.read_parquet(directory / f"entity_{e}.parquet") for e in ENTITY_COLS}
        return cls(
            booster=lgb.Booster(model_file=str(directory / "model.txt")),
            pipeline=FeaturePipeline.load(directory / "features.json"),
            calibrator=IsotonicCalibrator.from_dict(
                json.loads((directory / "calibrator.json").read_text())
            ),
            store=EntityStateStore.from_frames(frames),
            threshold=float(meta["threshold"]),
            metadata=meta,
        )


def _jsonable(v: Any) -> str | float | None:
    """Convert a cell to a JSON-safe value (NaN/NA -> None, categories -> str)."""
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, int | float | np.integer | np.floating):
        return float(v)
    return str(v)
