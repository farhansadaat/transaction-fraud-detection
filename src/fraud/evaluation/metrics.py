"""Classification metrics suited to rare-event detection.

Accuracy is meaningless here (predicting "never fraud" is ~96% accurate), so we report:

* **PR-AUC** (average precision): area under precision-recall; its baseline is the fraud
  rate, so it directly reflects performance on the rare class. Primary metric.
* **ROC-AUC**: probability a random fraud is scored above a random legit transaction.
  Useful for comparison with other work, but flattered by the huge number of easy negatives.
* **Brier score**: mean squared error of probabilities; lower = better calibrated + sharper.
* Precision / recall / confusion matrix at a specific decision threshold.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class ThresholdMetrics:
    """Confusion-matrix based metrics at one decision threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    alert_rate: float
    tp: int
    fp: int
    tn: int
    fn: int

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


def ranking_metrics(y_true: ArrayLike, scores: ArrayLike) -> dict[str, float]:
    """Threshold-free metrics: PR-AUC, ROC-AUC, Brier score, and the base fraud rate."""
    y = np.asarray(y_true)
    p = np.asarray(scores, dtype=float)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, np.clip(p, 0.0, 1.0))),
        "fraud_rate": float(y.mean()),
    }


def threshold_metrics(y_true: ArrayLike, scores: ArrayLike, threshold: float) -> ThresholdMetrics:
    """Precision, recall, F1, alert rate, and confusion counts when flagging ``score >= t``."""
    y = np.asarray(y_true).astype(bool)
    flag = np.asarray(scores, dtype=float) >= threshold
    tp = int(np.sum(flag & y))
    fp = int(np.sum(flag & ~y))
    fn = int(np.sum(~flag & y))
    tn = int(np.sum(~flag & ~y))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return ThresholdMetrics(
        threshold=threshold,
        precision=precision,
        recall=recall,
        f1=f1,
        alert_rate=float(flag.mean()),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def threshold_for_recall(y_true: ArrayLike, scores: ArrayLike, target_recall: float) -> float:
    """Highest threshold that still achieves at least ``target_recall``."""
    y = np.asarray(y_true).astype(bool)
    fraud_scores = np.sort(np.asarray(scores, dtype=float)[y])[::-1]
    if fraud_scores.size == 0:
        raise ValueError("No positive examples.")
    k = int(np.ceil(target_recall * fraud_scores.size))
    return float(fraud_scores[max(k, 1) - 1])


def bootstrap_ci(
    y_true: ArrayLike,
    scores: ArrayLike,
    metric: Callable[[NDArray[np.int64], NDArray[np.float64]], float],
    n_boot: int = 1_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a metric.

    With only tens of frauds in a test split, a single PR-AUC number can move a lot by
    chance; resampling transactions with replacement shows how much.
    """
    y = np.asarray(y_true).astype(np.int64)
    p = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if np.unique(y[idx]).size < 2:  # resample lacks one class; metric undefined
            continue
        stats.append(metric(y[idx], p[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
