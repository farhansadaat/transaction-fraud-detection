"""Logistic regression baseline.

A linear model is the honest yardstick: if gradient boosting can't clearly beat it, the
extra complexity isn't justified. Features are standardized so one regularization strength
applies evenly to all coefficients (the raw amount is in euros while V1-V28 are
roughly unit-scale PCA components).
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_logistic_regression(alpha: float, class_weight: str | None = "balanced") -> Pipeline:
    """Build an unfitted scaling + logistic-regression pipeline.

    Args:
        alpha: L2 regularization strength (larger = simpler model).
        class_weight: ``"balanced"`` up-weights fraud by (#legit / #fraud) in the loss.
    """
    clf = LogisticRegression(alpha=alpha, class_weight=class_weight, max_iter=2000)
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])
