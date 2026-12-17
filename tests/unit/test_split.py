"""Tests for the chronological split."""

import numpy as np
import pandas as pd
import pytest

from fraud.data.split import time_split


def _frame(n: int = 1_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Shuffled timestamps with duplicates, to check ordering and tie handling.
    t = rng.integers(0, 200, size=n)
    return pd.DataFrame({"t": t, "x": rng.normal(size=n)})


def test_partitions_are_strictly_ordered_in_time() -> None:
    s = time_split(_frame(), "t", 0.7, 0.15)
    assert s.train["t"].max() < s.valid["t"].min()
    assert s.valid["t"].max() < s.test["t"].min()


def test_every_row_lands_in_exactly_one_partition() -> None:
    df = _frame()
    s = time_split(df, "t", 0.7, 0.15)
    assert len(s.train) + len(s.valid) + len(s.test) == len(df)
    combined = pd.concat([s.train, s.valid, s.test]).index
    assert combined.is_unique


def test_fractions_are_approximately_respected() -> None:
    s = time_split(_frame(n=10_000), "t", 0.7, 0.15)
    assert abs(len(s.train) / 10_000 - 0.7) < 0.02
    assert abs(len(s.valid) / 10_000 - 0.15) < 0.02


@pytest.mark.parametrize(("train", "valid"), [(0.9, 0.1), (0.0, 0.5), (0.5, 1.2)])
def test_invalid_fractions_raise(train: float, valid: float) -> None:
    with pytest.raises(ValueError, match="Fractions"):
        time_split(_frame(), "t", train, valid)
