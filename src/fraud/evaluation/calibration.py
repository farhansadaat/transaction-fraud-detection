"""Probability calibration.

Class weighting and undersampling deliberately make the model over-predict fraud during
training, so raw scores are *rankings*, not probabilities. If the API returns
"fraud_probability = 0.8", 80% of such transactions should actually be fraud.
Isotonic regression learns a monotone mapping from raw score to observed fraud rate on
held-out data; because it is monotone, it preserves the ranking (ROC-AUC unchanged) and
only fixes the probability scale.

The fitted mapping is stored as two arrays and applied with linear interpolation, so the
API needs no pickled scikit-learn object.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibrator:
    """Monotone score -> probability mapping, serializable as plain lists."""

    def __init__(self) -> None:
        self.x: NDArray[np.float64] = np.array([0.0, 1.0])
        self.y: NDArray[np.float64] = np.array([0.0, 1.0])

    def fit(self, scores: ArrayLike, y_true: ArrayLike) -> IsotonicCalibrator:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(np.asarray(scores, dtype=float), np.asarray(y_true, dtype=float))
        self.x = np.asarray(iso.X_thresholds_, dtype=float)
        self.y = np.asarray(iso.y_thresholds_, dtype=float)
        return self

    def transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        result: NDArray[np.float64] = np.interp(np.asarray(scores, dtype=float), self.x, self.y)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"x": self.x.tolist(), "y": self.y.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> IsotonicCalibrator:
        cal = cls()
        cal.x = np.asarray(d["x"], dtype=float)
        cal.y = np.asarray(d["y"], dtype=float)
        return cal


def reliability_table(
    y_true: ArrayLike, probs: ArrayLike, n_bins: int = 10
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Per-bin mean predicted probability, observed fraud rate, and row count.

    Quantile bins (equal counts) are used because almost all predictions are near 0;
    uniform-width bins would leave the upper bins nearly empty.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    bin_idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    counts = np.bincount(bin_idx, minlength=len(edges) - 1).astype(np.float64)
    keep = counts > 0
    mean_pred = np.bincount(bin_idx, weights=p, minlength=len(counts))[keep] / counts[keep]
    observed = np.bincount(bin_idx, weights=y, minlength=len(counts))[keep] / counts[keep]
    return mean_pred, observed, counts[keep]


def expected_calibration_error(y_true: ArrayLike, probs: ArrayLike, n_bins: int = 10) -> float:
    """Count-weighted mean |observed fraud rate - mean predicted probability| across bins."""
    mean_pred, observed, counts = reliability_table(y_true, probs, n_bins)
    return float(np.sum(counts * np.abs(observed - mean_pred)) / counts.sum())
