"""Load the raw IEEE-CIS CSVs into one memory-efficient table, cached as Parquet.

The raw training data is ~590k transactions x ~430 columns. Reading it with default
float64 dtypes needs several GB of RAM; downcasting to float32 and storing strings as
categoricals roughly halves that, and the Parquet cache makes later loads take seconds.

Usage:
    python -m fraud.data.load      # builds data/processed/transactions.parquet
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import load_config

PARQUET_NAME = "transactions.parquet"


def _shrink(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64 -> float32 and convert string columns to ``category``."""
    out = df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if dtype == np.float64:
            out[col] = out[col].astype(np.float32)
        elif not pd.api.types.is_numeric_dtype(dtype):
            out[col] = out[col].astype("category")
    return out


def build_transactions_table(raw_dir: Path, id_col: str = "TransactionID") -> pd.DataFrame:
    """Read transaction + identity CSVs and left-join identity onto transactions.

    Only ~1/4 of transactions have identity (device/browser) rows, so a left join keeps
    every transaction and leaves identity columns missing where absent.
    """
    tx = pd.read_csv(raw_dir / "train_transaction.csv", engine="pyarrow")
    ident = pd.read_csv(raw_dir / "train_identity.csv", engine="pyarrow")
    # Identity columns are named id-01 in some releases and id_01 in others; normalize.
    ident.columns = [c.replace("-", "_") for c in ident.columns]
    df = tx.merge(ident, on=id_col, how="left", validate="one_to_one")
    df["has_identity"] = df[id_col].isin(ident[id_col]).astype(np.int8)
    return _shrink(df)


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
    """Build the Parquet cache from the raw CSVs."""
    cfg = load_config()
    df = build_transactions_table(cfg.paths.raw_dir, cfg.data.id_col)
    cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.paths.processed_dir / PARQUET_NAME
    df.to_parquet(out, index=False)
    mem_mb = df.memory_usage(deep=True).sum() / 1e6
    print(f"Wrote {out}: {len(df):,} rows x {df.shape[1]} cols ({mem_mb:,.0f} MB in memory)")


if __name__ == "__main__":
    main()
