"""Shared fixtures: synthetic IEEE-CIS-shaped data and a model trained on it.

Real data is never used in tests, so CI runs without Kaggle credentials. The synthetic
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
from fraud.features.schema import CATEGORICAL_COLS, ID_COL, NUMERIC_COLS, TARGET_COL, TIME_COL


def make_synthetic_transactions(n: int = 2_000, seed: int = 0) -> pd.DataFrame:
    """Generate ``n`` transactions shaped like the IEEE-CIS training table."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            ID_COL: np.arange(3_000_000, 3_000_000 + n),
            TIME_COL: np.sort(rng.integers(86_400, 86_400 * 60, size=n)),
            "card1": rng.choice([1000, 2000, 3000, 4000, 5000, 6000], size=n),
            "card2": rng.choice([100.0, 200.0, np.nan], size=n),
            "addr1": rng.choice([300.0, 310.0, np.nan], size=n),
        }
    )
    for col in NUMERIC_COLS:
        if col not in df:
            df[col] = rng.gamma(2.0, 20.0, size=n)
    df["D1"] = rng.integers(0, 30, size=n).astype(float)
    df["has_identity"] = rng.integers(0, 2, size=n)
    choices = {
        "ProductCD": ["W", "C", "H", "R", "S"],
        "card4": ["visa", "mastercard", "discover"],
        "card6": ["debit", "credit"],
        "P_emaildomain": ["gmail.com", "yahoo.com", "anonymous.com", None],
        "R_emaildomain": ["gmail.com", None],
        "M4": ["M0", "M1", "M2", None],
        "M5": ["T", "F", None],
        "M6": ["T", "F", None],
        "DeviceType": ["desktop", "mobile", None],
    }
    for col in CATEGORICAL_COLS:
        df[col] = rng.choice(np.array(choices[col], dtype=object), size=n)

    logit = -3.5 + 0.02 * (df["TransactionAmt"] - 40) + 1.5 * (df["ProductCD"] == "C")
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
