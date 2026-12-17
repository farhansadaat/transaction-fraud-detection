"""Column names for the ULB credit-card fraud dataset.

The raw data has ``Time`` (seconds since the first transaction in the file), ``Amount``
(EUR), and ``V1``-``V28``: principal components of the original card/transaction features,
anonymized by the data provider for confidentiality.
"""

from __future__ import annotations

TIME_COL = "Time"
AMOUNT_COL = "Amount"
TARGET_COL = "Class"
ID_COL = "TransactionID"

PCA_COLS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))

# Every raw field a caller must provide to score a transaction.
RAW_INPUT_COLS: tuple[str, ...] = (TIME_COL, AMOUNT_COL, *PCA_COLS)
