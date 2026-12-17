"""Categorical encoders fitted on the training split only.

Both encoders store their fitted state as plain dicts so the exact same mapping can be
saved with the model and reloaded by the API.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

OTHER = "__other__"


def as_str(s: pd.Series) -> pd.Series:
    """Normalize values to strings ("12.0" and 12 -> "12"), keeping missing as <NA>."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s).round().astype("Int64").astype("string")
    return s.astype("string")


class VocabularyEncoder:
    """Map string categories to a fixed vocabulary for native categorical handling.

    Categories seen fewer than ``min_count`` times in training, and categories never seen
    in training, become ``__other__``. A fixed vocabulary matters: LightGBM identifies
    categories by integer code, so train and serving must use the same code for "visa".
    """

    def __init__(self, min_count: int = 50) -> None:
        self.min_count = min_count
        self.vocab: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame, cols: Iterable[str]) -> VocabularyEncoder:
        """Learn the vocabulary of each column from training data."""
        for col in cols:
            counts = as_str(df[col]).value_counts(dropna=True)
            kept = sorted(str(v) for v in counts[counts >= self.min_count].index)
            self.vocab[col] = [*kept, OTHER]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the encoded columns as pandas ``Categorical`` with fixed categories."""
        out = {}
        for col, cats in self.vocab.items():
            s = as_str(df[col])
            known = s.isin(cats) | s.isna()
            s = s.where(known, OTHER)
            out[col] = pd.Categorical(s, categories=cats)
        return pd.DataFrame(out, index=df.index)

    def to_dict(self) -> dict[str, Any]:
        return {"min_count": self.min_count, "vocab": self.vocab}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VocabularyEncoder:
        enc = cls(min_count=int(d["min_count"]))
        enc.vocab = {k: list(v) for k, v in d["vocab"].items()}
        return enc


class FrequencyEncoder:
    """Replace a high-cardinality ID with how often it appeared in training (a share).

    Card numbers and addresses have thousands of values, too many to one-hot encode.
    Frequency is a compact, leak-free signal ("is this a common or a rare card?").
    Unseen values get 0.0; missing values stay NaN.
    """

    def __init__(self) -> None:
        self.freqs: dict[str, dict[str, float]] = {}

    def fit(self, df: pd.DataFrame, cols: Iterable[str]) -> FrequencyEncoder:
        """Learn value frequencies of each column from training data."""
        for col in cols:
            share = as_str(df[col]).value_counts(normalize=True, dropna=True)
            self.freqs[col] = {str(k): float(v) for k, v in share.items()}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ``<col>_freq`` columns."""
        out = {}
        for col, mapping in self.freqs.items():
            s = as_str(df[col])
            mapped = s.map(mapping).astype("float64")
            out[f"{col}_freq"] = mapped.where(s.isna(), mapped.fillna(0.0))
        return pd.DataFrame(out, index=df.index)

    def to_dict(self) -> dict[str, Any]:
        return {"freqs": self.freqs}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FrequencyEncoder:
        enc = cls()
        enc.freqs = {k: dict(v) for k, v in d["freqs"].items()}
        return enc
