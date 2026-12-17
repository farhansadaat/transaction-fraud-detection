"""Tests for raw-data loading, using a tiny CSV shaped like ``creditcard.csv``."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud.data.load import build_transactions_table, load_transactions
from fraud.features.schema import PCA_COLS


def test_build_adds_id_and_sets_dtypes(tmp_path: Path) -> None:
    raw = pd.DataFrame({"Time": [0, 1, 1], "Amount": [9.99, 1.0, 50.0], "Class": [0, 1, 0]})
    for c in PCA_COLS:
        raw[c] = 0.1
    raw.to_csv(tmp_path / "creditcard.csv", index=False)

    df = build_transactions_table(tmp_path)
    assert df["TransactionID"].tolist() == [0, 1, 2]  # file order, stable for ties
    assert df["Time"].dtype == np.float64
    assert df["V1"].dtype == np.float32
    assert df["Class"].dtype == np.int8


def test_load_raises_helpful_error_when_cache_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        load_transactions(tmp_path)
