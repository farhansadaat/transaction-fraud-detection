"""Static evaluation figures (PNG) for the README and MLflow.

Colors follow a fixed categorical order (series keep their color across every figure) and a
single-hue sequential ramp for magnitudes. Text uses neutral inks, never series colors.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.metrics import precision_recall_curve, roc_curve

from fraud.evaluation.calibration import reliability_table
from fraud.evaluation.metrics import ThresholdMetrics
from fraud.evaluation.threshold import CostCurve

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")  # fixed categorical order
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
REFERENCE = "#9c9c9c"

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "legend.labelcolor": TEXT,
        "lines.linewidth": 2,
    }
)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_pr_curves(y_true: ArrayLike, scores_by_model: Mapping[str, ArrayLike], path: Path) -> Path:
    """Precision-recall curves for several models, with the no-skill baseline."""
    y = np.asarray(y_true)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for color, (name, scores) in zip(SERIES, scores_by_model.items(), strict=False):
        precision, recall, _ = precision_recall_curve(y, np.asarray(scores))
        ax.plot(recall, precision, color=color, label=name)
    ax.axhline(
        y.mean(), color=REFERENCE, linestyle="--", linewidth=1, label="No skill (fraud rate)"
    )
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.set_title("Precision-recall (test set)")
    ax.legend(loc="lower left")
    return _save(fig, path)


def plot_roc_curves(
    y_true: ArrayLike, scores_by_model: Mapping[str, ArrayLike], path: Path
) -> Path:
    """ROC curves for several models, with the random-classifier diagonal."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for color, (name, scores) in zip(SERIES, scores_by_model.items(), strict=False):
        fpr, tpr, _ = roc_curve(np.asarray(y_true), np.asarray(scores))
        ax.plot(fpr, tpr, color=color, label=name)
    ax.plot([0, 1], [0, 1], color=REFERENCE, linestyle="--", linewidth=1, label="Random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    ax.set_title("ROC (test set)")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_calibration(
    y_true: ArrayLike, probs_by_model: Mapping[str, ArrayLike], path: Path
) -> Path:
    """Reliability diagram over fixed log-spaced bins, labeled with each bin's row count.

    The y-axis is symlog so bins with zero observed fraud stay visible at the bottom.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for color, (name, probs) in zip(SERIES, probs_by_model.items(), strict=False):
        mean_pred, observed, counts = reliability_table(y_true, probs)
        ax.plot(mean_pred, observed, color=color, marker="o", markersize=6, label=name)
        for x, y, n in zip(mean_pred, observed, counts, strict=True):
            ax.annotate(
                f"n={int(n):,}",
                (x, y),
                textcoords="offset points",
                xytext=(4, 5),
                fontsize=7,
                color=TEXT_2,
            )
    lims = (1e-5, 1.0)
    ax.plot(lims, lims, color=REFERENCE, linestyle="--", linewidth=1, label="Perfectly calibrated")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set(xlim=lims, ylim=(0, 1.0))
    ax.set(xlabel="Mean predicted probability (log)", ylabel="Observed fraud rate (symlog)")
    ax.set_title("Calibration (test set, fixed log-spaced bins)")
    ax.legend(loc="upper left")
    return _save(fig, path)


def plot_confusion_matrix(m: ThresholdMetrics, path: Path) -> Path:
    """2x2 confusion matrix with counts and row percentages."""
    cells = np.array([[m.tn, m.fp], [m.fn, m.tp]], dtype=float)
    row_share = cells / cells.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ink = "white" if row_share[i, j] > 0.6 else TEXT
            label = f"{int(cells[i, j]):,}\n({row_share[i, j]:.1%} of row)"
            ax.text(j, i, label, ha="center", va="center", color=ink)
    ax.set_xticks([0, 1], ["Approve", "Flag"])
    ax.set_yticks([0, 1], ["Legit", "Fraud"])
    ax.set(xlabel="Decision", ylabel="Actual")
    ax.set_title(f"Confusion matrix @ threshold {m.threshold:.3f} (test)")
    return _save(fig, path)


def plot_cost_curve(curve: CostCurve, approve_all_cost: float, path: Path) -> Path:
    """Total business cost vs threshold, marking the chosen minimum."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve.thresholds, curve.costs / 1e3, color=SERIES[0], label="Model")
    ax.axhline(
        approve_all_cost / 1e3,
        color=REFERENCE,
        linestyle="--",
        linewidth=1,
        label="Approve everything (no model)",
    )
    best = curve.best_threshold
    ax.plot([best], [curve.best_cost / 1e3], "o", color=SERIES[0], markersize=8)
    ax.annotate(
        f"min cost @ {best:.3f}",
        (best, curve.best_cost / 1e3),
        textcoords="offset points",
        xytext=(-20, 18),
        color=TEXT,
    )
    ax.set(
        xlabel="Decision threshold (calibrated probability)", ylabel="Total cost (EUR thousands)"
    )
    ax.set_xscale("log")
    ax.set_title("Business cost vs threshold (validation set)")
    ax.legend(loc="upper center")
    return _save(fig, path)
