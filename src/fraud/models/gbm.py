"""LightGBM training with three strategies for class imbalance.

With ~3.5% fraud, an unweighted model's loss is dominated by legit transactions. Options:

* ``none``: train as-is. Trees still rank well; probabilities stay roughly calibrated.
* ``class_weight``: multiply each fraud's loss by #legit/#fraud, so both classes contribute
  equally. Changes what the trees optimize; inflates predicted probabilities.
* ``undersample``: keep every fraud, randomly keep ``k`` legit rows per fraud. Much faster
  to train, but throws away most legit examples; also inflates probabilities.

All variants use early stopping on the validation set's average precision (PR-AUC).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from fraud.config import ModelsConfig

ImbalanceStrategy = Literal["none", "class_weight", "undersample"]
IMBALANCE_STRATEGIES: tuple[ImbalanceStrategy, ...] = ("none", "class_weight", "undersample")


@dataclass(frozen=True)
class GbmResult:
    """A trained booster plus what was used to train it."""

    booster: lgb.Booster
    params: dict[str, str | int | float]
    best_iteration: int
    train_rows: int


def undersample(
    X: pd.DataFrame, y: pd.Series, neg_per_pos: int, seed: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Keep all positives and ``neg_per_pos`` randomly chosen negatives per positive."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y.to_numpy() == 1)
    neg = np.flatnonzero(y.to_numpy() == 0)
    n_neg = min(len(neg), neg_per_pos * len(pos))
    keep = np.sort(np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)]))
    return X.iloc[keep], y.iloc[keep]


def train_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    strategy: ImbalanceStrategy,
    cfg: ModelsConfig,
    seed: int,
) -> GbmResult:
    """Train one LightGBM model with the given imbalance strategy and early stopping."""
    params: dict[str, str | int | float] = {
        **cfg.lgbm_params,
        "metric": "average_precision",
        "seed": seed,
    }
    if strategy == "undersample":
        X_train, y_train = undersample(X_train, y_train, cfg.undersample_neg_per_pos, seed)
    elif strategy == "class_weight":
        n_pos = int(y_train.sum())
        params["scale_pos_weight"] = (len(y_train) - n_pos) / n_pos

    train_set = lgb.Dataset(X_train, label=y_train)
    valid_set = lgb.Dataset(X_valid, label=y_valid, reference=train_set)
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=cfg.lgbm_max_rounds,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(cfg.lgbm_early_stopping_rounds, verbose=False)],
    )
    return GbmResult(
        booster=booster,
        params=params,
        best_iteration=int(booster.best_iteration),
        train_rows=len(X_train),
    )
