"""Typed project configuration loaded from ``configs/config.yaml``.

All scripts read settings from one validated object instead of scattering constants,
so a reviewer can see every assumption (split fractions, cost model, paths) in one file.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PathsConfig(_Frozen):
    """Filesystem locations, relative to the project root unless absolute."""

    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    reports_dir: Path
    figures_dir: Path

    def resolved(self, root: Path) -> PathsConfig:
        """Return a copy with every relative path anchored at ``root``."""
        return PathsConfig(**{name: (p if p.is_absolute() else root / p) for name, p in self})


class DataConfig(_Frozen):
    """Dataset identity and key column names."""

    kaggle_competition: str
    target: str
    time_col: str
    id_col: str


class SplitConfig(_Frozen):
    """Chronological split fractions; the test fraction is the remainder."""

    train_frac: float = Field(gt=0, lt=1)
    valid_frac: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _leave_room_for_test(self) -> SplitConfig:
        if self.train_frac + self.valid_frac >= 1:
            raise ValueError("train_frac + valid_frac must be < 1 to leave a test set")
        return self


class CostConfig(_Frozen):
    """Business-cost assumptions used to choose the decision threshold."""

    chargeback_fee: float = Field(ge=0)
    false_positive_cost: float = Field(ge=0)


class ModelsConfig(_Frozen):
    """Model hyperparameters."""

    logreg_alpha: float = Field(gt=0)
    lgbm_params: dict[str, str | int | float]
    lgbm_max_rounds: int = Field(gt=0)
    lgbm_early_stopping_rounds: int = Field(gt=0)
    undersample_neg_per_pos: int = Field(gt=0)


class MlflowConfig(_Frozen):
    """Experiment-tracking settings."""

    tracking_uri: str
    experiment_name: str
    registered_model_name: str


class Config(_Frozen):
    """Root configuration object."""

    seed: int
    paths: PathsConfig
    data: DataConfig
    split: SplitConfig
    cost: CostConfig
    models: ModelsConfig
    mlflow: MlflowConfig


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Load and validate the YAML config, anchoring relative paths at the project root.

    Args:
        path: Path to a YAML file matching the :class:`Config` schema.

    Returns:
        A validated, immutable :class:`Config`.
    """
    path = Path(path)
    with path.open() as f:
        raw = yaml.safe_load(f)
    cfg = Config.model_validate(raw)
    return cfg.model_copy(update={"paths": cfg.paths.resolved(PROJECT_ROOT)})
