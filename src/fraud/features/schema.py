"""Raw input columns the model uses, grouped by how they are treated.

IEEE-CIS has ~430 columns, most of them anonymized Vesta-engineered "V" features. We use a
curated subset of interpretable raw fields: it keeps the serving API's input contract
small enough to be realistic, and every feature can be explained to a reviewer.
"""

from __future__ import annotations

TIME_COL = "TransactionDT"
AMOUNT_COL = "TransactionAmt"
TARGET_COL = "isFraud"
ID_COL = "TransactionID"

SECONDS_PER_DAY = 86_400

# String-valued categoricals with small vocabularies -> native categorical features.
CATEGORICAL_COLS: tuple[str, ...] = (
    "ProductCD",
    "card4",  # card network (visa, mastercard, ...)
    "card6",  # debit / credit
    "P_emaildomain",  # purchaser email domain
    "R_emaildomain",  # recipient email domain
    "M4",
    "M5",
    "M6",  # anonymized match flags (e.g. name on card matches address)
    "DeviceType",
)

# High-cardinality ID-like codes -> frequency encoded (how common is this card/address?).
FREQUENCY_COLS: tuple[str, ...] = ("card1", "card2", "addr1", "uid")

# Numeric columns passed through unchanged (gradient boosting handles missing values).
NUMERIC_COLS: tuple[str, ...] = (
    AMOUNT_COL,
    "card3",
    "card5",
    "addr2",
    "dist1",
    *(f"C{i}" for i in range(1, 15)),  # counts (e.g. addresses linked to the card)
    "D1",
    "D2",
    "D3",
    "D4",
    "D10",
    "D15",  # time deltas in days (e.g. days since previous transaction)
    "has_identity",
)

# Every raw column a caller must be able to provide (missing values allowed for most).
RAW_INPUT_COLS: tuple[str, ...] = (
    TIME_COL,
    "card1",
    "card2",
    "addr1",
    *CATEGORICAL_COLS,
    *(c for c in NUMERIC_COLS if c not in {"card1", "card2", "addr1"}),
)
