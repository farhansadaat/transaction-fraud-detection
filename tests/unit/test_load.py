"""Tests for raw-data loading, using tiny CSVs shaped like the Kaggle files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud.data.load import build_transactions_table, load_transactions


def _write_raw(raw: Path) -> None:
    pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "isFraud": [0, 1, 0],
            "TransactionDT": [86400, 86500, 90000],
            "TransactionAmt": [10.5, 99.0, 3.25],
            "ProductCD": ["W", "C", "W"],
        }
    ).to_csv(raw / "train_transaction.csv", index=False)
    pd.DataFrame({"TransactionID": [2], "id-01": [-5.0], "DeviceType": ["mobile"]}).to_csv(
        raw / "train_identity.csv", index=False
    )


def test_build_joins_identity_and_shrinks_dtypes(tmp_path: Path) -> None:
    _write_raw(tmp_path)
    df = build_transactions_table(tmp_path)
    assert len(df) == 3  # left join keeps every transaction
    assert df["has_identity"].tolist() == [0, 1, 0]
    assert "id_01" in df.columns  # normalized column name
    assert df["TransactionAmt"].dtype == np.float32
    assert isinstance(df["ProductCD"].dtype, pd.CategoricalDtype)


def test_load_raises_helpful_error_when_cache_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        load_transactions(tmp_path)
