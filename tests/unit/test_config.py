"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from fraud.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config


def test_default_config_loads_and_resolves_paths() -> None:
    cfg = load_config()
    assert cfg.paths.raw_dir == PROJECT_ROOT / "data" / "raw"
    assert cfg.split.train_frac + cfg.split.valid_frac < 1


def test_split_must_leave_room_for_test(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    raw["split"] = {"train_frac": 0.8, "valid_frac": 0.2}
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="leave a test set"):
        load_config(bad)


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    raw["cost"]["typo_fee"] = 1.0
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(bad)
