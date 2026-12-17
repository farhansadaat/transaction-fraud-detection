"""Feature construction shared by training, evaluation, and the API.

Every feature is computed from the transaction itself, so there is no fitted state and
nothing that can differ between training and serving: the API calls this same function.

Why no per-card history features? This dataset has no card or customer identifier, so
"how unusual is this amount *for this card*" cannot be computed. That is the main
limitation of the dataset (see README).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.features.schema import AMOUNT_COL, PCA_COLS, TIME_COL

SECONDS_PER_HOUR = 3_600
DERIVED_FEATURES: tuple[str, ...] = ("hour", "amt_log", "amt_cents")
FEATURE_NAMES: tuple[str, ...] = (*PCA_COLS, AMOUNT_COL, *DERIVED_FEATURES)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw transactions -> model matrix with a fixed column order.

    Derived features:
        hour: hour of day, assuming the file starts at midnight (the transaction volume
            dip ~1-7h into each day supports this; see the EDA notebook). Fraud is
            relatively more common at night, when legitimate volume is low.
        amt_log: log(1 + amount); amounts are heavy-tailed, which matters for the
            linear baseline (trees are invariant to monotone transforms).
        amt_cents: fractional part of the amount; e.g. round test charges of 1.00 vs
            converted amounts like 1.37.

    ``Time`` itself is *not* a feature: it only counts seconds from the start of the file,
    so a model using it would learn "when in this particular 48-hour window", which does
    not generalize to future data.
    """
    seconds = raw[TIME_COL].astype("float64")
    amount = raw[AMOUNT_COL].astype("float64")
    out = raw[list(PCA_COLS)].astype("float64").copy()
    out[AMOUNT_COL] = amount
    out["hour"] = (seconds // SECONDS_PER_HOUR) % 24
    out["amt_log"] = np.log1p(amount)
    out["amt_cents"] = (amount - np.floor(amount)).round(2)
    return out[list(FEATURE_NAMES)]
