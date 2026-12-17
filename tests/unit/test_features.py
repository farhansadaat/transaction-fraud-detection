"""Tests for feature construction."""

import numpy as np
import pandas as pd
import pytest

from fraud.features.row import FEATURE_NAMES, build_features
from fraud.features.schema import PCA_COLS


def _raw(time: list[float], amount: list[float]) -> pd.DataFrame:
    df = pd.DataFrame({"Time": time, "Amount": amount})
    for c in PCA_COLS:
        df[c] = 0.5
    return df


def test_columns_and_order_are_fixed() -> None:
    X = build_features(_raw([0.0], [1.0]))
    assert list(X.columns) == list(FEATURE_NAMES)
    assert all(X.dtypes == np.float64)


def test_hour_wraps_across_days() -> None:
    X = build_features(_raw([0.0, 3_599.0, 3_600.0, 90_000.0], [1.0] * 4))
    assert X["hour"].tolist() == [0.0, 0.0, 1.0, 1.0]  # 90,000 s = day 2, 01:00


def test_amount_features() -> None:
    X = build_features(_raw([0.0, 0.0, 0.0], [0.0, 1.37, 100.0]))
    assert X["amt_log"].tolist() == pytest.approx([0.0, np.log1p(1.37), np.log1p(100.0)])
    assert X["amt_cents"].tolist() == pytest.approx([0.0, 0.37, 0.0])


def test_raw_time_is_not_a_feature() -> None:
    """Seconds-since-file-start would let the model memorize the collection window."""
    assert "Time" not in FEATURE_NAMES


def test_input_row_order_and_index_preserved() -> None:
    raw = _raw([10.0, 5.0], [2.0, 3.0])
    raw.index = pd.Index([7, 3])
    X = build_features(raw)
    assert X.index.tolist() == [7, 3]
    assert X["Amount"].tolist() == [2.0, 3.0]
