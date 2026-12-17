"""Chronological train / validation / test split.

Why time-based instead of random? Fraud patterns drift and fraudsters reuse cards over
days. A random split puts transactions from the same card and the same week in both train
and test, so the model is graded on the near-copy of what it memorized and scores look
better than they will in production. Splitting by time means the model is always evaluated
on transactions that happen strictly *after* everything it was trained on, which is exactly
how it is used once deployed.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    """The three chronological partitions plus the time cut-offs used to create them."""

    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    valid_start: float
    test_start: float


def time_split(df: pd.DataFrame, time_col: str, train_frac: float, valid_frac: float) -> TimeSplit:
    """Split rows into train/valid/test by timestamp quantiles.

    Cut-offs are timestamps, not row positions, so rows sharing a timestamp always land
    in the same partition and every train row is strictly earlier than every valid row
    (and likewise valid vs test).

    Args:
        df: Data containing ``time_col``.
        time_col: Column with a monotonically meaningful time value (seconds).
        train_frac: Approximate fraction of rows for training (earliest).
        valid_frac: Approximate fraction of rows for validation (next).

    Returns:
        A :class:`TimeSplit`; each partition is sorted by time.
    """
    if not 0 < train_frac < 1 or not 0 < valid_frac < 1 or train_frac + valid_frac >= 1:
        raise ValueError("Fractions must be in (0, 1) and sum to less than 1.")
    ordered = df.sort_values(time_col, kind="stable")
    t = ordered[time_col]
    valid_start = float(t.quantile(train_frac, interpolation="higher"))
    test_start = float(t.quantile(train_frac + valid_frac, interpolation="higher"))
    train = ordered[t < valid_start]
    valid = ordered[(t >= valid_start) & (t < test_start)]
    test = ordered[t >= test_start]
    if train.empty or valid.empty or test.empty:
        raise ValueError("A partition is empty; not enough distinct timestamps for this split.")
    return TimeSplit(train, valid, test, valid_start, test_start)
