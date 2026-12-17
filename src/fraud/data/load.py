"""Load the raw CSV into a typed table, cached as Parquet.

Usage:
    python -m fraud.data.load      # builds data/processed/transactions.parquet
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import load_config
from fraud.features.schema import AMOUNT_COL, ID_COL, PCA_COLS, TARGET_COL, TIME_COL

PARQUET_NAME = "transactions.parquet"


def build_transactions_table(raw_dir: Path) -> pd.DataFrame:
    """Read ``creditcard.csv``, add a stable row ID, and set compact dtypes.

    The raw file has no transaction ID; the row number (file order is time order) is
    used as one so that transactions sharing a timestamp have a deterministic order.
    """
    df = pd.read_csv(raw_dir / "creditcard.csv", engine="pyarrow")
    df.insert(0, ID_COL, np.arange(len(df), dtype=np.int64))
    return df.astype(
        {
            TIME_COL: np.float64,
            AMOUNT_COL: np.float64,
            TARGET_COL: np.int8,
            **dict.fromkeys(PCA_COLS, np.float32),
        }
    )


def load_transactions(
    processed_dir: Path | None = None, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Load the cached transactions table (optionally only some columns).

    Raises:
        FileNotFoundError: if the Parquet cache has not been built yet.
    """
    if processed_dir is None:
        processed_dir = load_config().paths.processed_dir
    path = processed_dir / PARQUET_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `make data` first.")
    return pd.read_parquet(path, columns=list(columns) if columns is not None else None)


def main() -> None:
    """Build the Parquet cache from the raw CSV."""
    cfg = load_config()
    df = build_transactions_table(cfg.paths.raw_dir)
    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.paths.processed_dir / PARQUET_NAME
    df.to_parquet(out, index=False)
    print(f"Wrote {out}: {len(df):,} rows x {df.shape[1]} cols")


if __name__ == "__main__":
    main()
