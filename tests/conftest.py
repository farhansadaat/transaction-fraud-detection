"""Shared fixtures: synthetic data with the dataset's schema, and a model trained on it.

Real data is never used in tests, so CI runs without downloading anything. The synthetic
fraud label depends on a few features so that models trained on it learn something.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fraud.config import Config, load_config
from fraud.features.schema import AMOUNT_COL, ID_COL, PCA_COLS, TARGET_COL, TIME_COL


def make_synthetic_transactions(n: int = 2_000, seed: int = 0) -> pd.DataFrame:
    """Generate ``n`` time-ordered transactions shaped like ``creditcard.csv``."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(PCA_COLS))), columns=list(PCA_COLS))
    df.insert(0, TIME_COL, np.sort(rng.integers(0, 172_800, size=n)).astype(float))
    df.insert(0, ID_COL, np.arange(n))
    df[AMOUNT_COL] = np.round(rng.gamma(1.5, 60.0, size=n), 2)
    logit = -4.0 - 1.5 * df["V14"] + 1.0 * df["V4"] + 0.004 * df[AMOUNT_COL]
    df[TARGET_COL] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    return make_synthetic_transactions()


def tmp_config(tmp_path: Path) -> Config:
    """Project config with outputs redirected to ``tmp_path`` and a fast model."""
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


@dataclass(frozen=True)
class TrainedModel:
    cfg: Config
    summary: dict[str, Any]

    @property
    def model_dir(self) -> Path:
        return self.cfg.paths.artifacts_dir / "model"


@pytest.fixture(scope="session")
def trained(tmp_path_factory: pytest.TempPathFactory) -> TrainedModel:
    """Run the real training pipeline once on synthetic data (shared across tests)."""
    from fraud.models.train import run_training

    cfg = tmp_config(tmp_path_factory.mktemp("train"))
    summary = run_training(make_synthetic_transactions(n=4_000, seed=1), cfg, register=True)
    return TrainedModel(cfg, summary)
