"""Row-level features derived from a transaction's own fields (no history needed).

``TransactionDT`` is seconds from an undisclosed reference time, so we can recover
hour-of-day and a *relative* day-of-week, but not real calendar dates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.features.encoding import as_str
from fraud.features.schema import AMOUNT_COL, SECONDS_PER_DAY, TIME_COL

ROW_FEATURES: tuple[str, ...] = ("hour", "day_of_week", "amt_log", "amt_cents", "uid")


def add_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time, amount, and card-identity features computed from each row alone.

    Features:
        hour, day_of_week: fraud rates vary by time of day/week.
        amt_log: amounts are heavy-tailed; log compresses them (helps linear models).
        amt_cents: the fractional part of the amount. Non-zero cents in "round" products
            can indicate currency conversion, i.e. a foreign card.
        uid: a proxy for "the same card holder". IEEE-CIS has no customer ID, but
            ``D1`` is "days since the card was first used", so ``day - D1`` is the card's
            first-use day, a value that stays fixed for one card across transactions.
            Combined with card number (card1) and billing region (addr1), this
            approximates a unique card account.

    Returns:
        A copy of ``df`` with the new columns appended.
    """
    out = df.copy()
    seconds = out[TIME_COL].astype("float64")
    day = (seconds // SECONDS_PER_DAY).astype("float64")
    out["hour"] = (seconds // 3600) % 24
    out["day_of_week"] = day % 7

    amt = out[AMOUNT_COL].astype("float64")
    out["amt_log"] = np.log1p(amt)
    out["amt_cents"] = (amt - np.floor(amt)).round(3)

    first_use_day = day - out["D1"].astype("float64")
    out["uid"] = _as_key(out["card1"]) + "_" + _as_key(out["addr1"]) + "_" + _as_key(first_use_day)
    return out


def _as_key(s: pd.Series) -> pd.Series:
    """Render numeric IDs as stable strings ("12.0" and 12 -> "12"; missing -> "NA")."""
    return as_str(pd.to_numeric(s, errors="coerce")).fillna("NA")
