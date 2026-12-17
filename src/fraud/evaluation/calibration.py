"""Probability calibration (Platt scaling) and calibration error.

Class weighting and undersampling deliberately make a model over-predict fraud, so raw
scores are *rankings*, not probabilities. If the API returns "fraud_probability = 0.8",
about 80% of such transactions should actually be fraud.

Platt scaling fits ``p = sigmoid(a * logit(score) + b)`` on held-out data. With only two
parameters it is stable even with the few dozen frauds in our validation split, where
isotonic regression (a free-form step function) would overfit. It is monotone, so the
ranking (and ROC-AUC) is unchanged; only the probability scale is fixed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.linear_model import LogisticRegression

_EPS = 1e-7


def _logit(scores: ArrayLike) -> NDArray[np.float64]:
    p = np.clip(np.asarray(scores, dtype=np.float64), _EPS, 1 - _EPS)
    result: NDArray[np.float64] = np.log(p / (1 - p))
    return result


class PlattCalibrator:
    """Two-parameter sigmoid mapping from raw score to calibrated probability."""

    def __init__(self, a: float = 1.0, b: float = 0.0) -> None:
        self.a = a
        self.b = b

    def fit(self, scores: ArrayLike, y_true: ArrayLike) -> PlattCalibrator:
        # Unregularized (alpha=0): the maximum-likelihood a and b.
        lr = LogisticRegression(alpha=0.0)
        lr.fit(_logit(scores).reshape(-1, 1), np.asarray(y_true))
        self.a = float(lr.coef_[0, 0])
        self.b = float(lr.intercept_[0])
        return self

    def transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        z = self.a * _logit(scores) + self.b
        result: NDArray[np.float64] = 1.0 / (1.0 + np.exp(-z))
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"a": self.a, "b": self.b}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlattCalibrator:
        return cls(a=float(d["a"]), b=float(d["b"]))


# Fixed, roughly log-spaced bin edges. Equal-count (quantile) bins collapse here because
# almost every prediction is a near-identical tiny probability, and the few collapsed bins
# then hide miscalibration in the high-risk tail, which is where decisions are made.
CALIBRATION_BIN_EDGES: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0)


def reliability_table(
    y_true: ArrayLike, probs: ArrayLike, edges: tuple[float, ...] = CALIBRATION_BIN_EDGES
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Per-bin mean predicted probability, observed fraud rate, and row count.

    Empty bins are dropped.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    bin_idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    counts = np.bincount(bin_idx, minlength=len(edges) - 1).astype(np.float64)
    keep = counts > 0
    mean_pred = np.bincount(bin_idx, weights=p, minlength=len(counts))[keep] / counts[keep]
    observed = np.bincount(bin_idx, weights=y, minlength=len(counts))[keep] / counts[keep]
    return mean_pred, observed, counts[keep]


def expected_calibration_error(y_true: ArrayLike, probs: ArrayLike) -> float:
    """Count-weighted mean |observed fraud rate - mean predicted probability| across bins."""
    mean_pred, observed, counts = reliability_table(y_true, probs)
    return float(np.sum(counts * np.abs(observed - mean_pred)) / counts.sum())
