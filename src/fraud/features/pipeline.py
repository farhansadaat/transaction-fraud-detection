"""End-to-end feature pipeline shared by training and serving.

Two stages, deliberately separated:

1. :func:`add_stateless_and_history_features` - row features plus point-in-time
   aggregates. Needs the full chronological history but **no labels and no fitting**, so it
   is safe to run on all data before splitting.
2. :class:`FeaturePipeline` - encoders that *learn* from data (vocabularies, frequencies).
   These are fitted on the training split only, then applied to validation/test/live data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from fraud.features.aggregates import AGGREGATE_FEATURES, add_entity_aggregates
from fraud.features.encoding import FrequencyEncoder, VocabularyEncoder
from fraud.features.row import add_row_features
from fraud.features.schema import CATEGORICAL_COLS, FREQUENCY_COLS, NUMERIC_COLS

DERIVED_NUMERIC: tuple[str, ...] = ("hour", "day_of_week", "amt_log", "amt_cents")


def add_stateless_and_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Batch path: add row features, then point-in-time entity aggregates."""
    return add_entity_aggregates(add_row_features(df))


class FeaturePipeline:
    """Fit-on-train encoders producing the final model matrix.

    Output columns: raw numerics, derived row features, frequency encodings, entity
    aggregates (all float), plus categorical columns as pandas ``Categorical``.
    """

    def __init__(self, min_category_count: int = 50) -> None:
        self.vocab = VocabularyEncoder(min_count=min_category_count)
        self.freq = FrequencyEncoder()
        self._fitted = False

    @property
    def numeric_features(self) -> list[str]:
        return [
            *NUMERIC_COLS,
            *DERIVED_NUMERIC,
            *(f"{c}_freq" for c in FREQUENCY_COLS),
            *AGGREGATE_FEATURES,
        ]

    @property
    def categorical_features(self) -> list[str]:
        return list(CATEGORICAL_COLS)

    @property
    def feature_names(self) -> list[str]:
        return [*self.numeric_features, *self.categorical_features]

    def fit(self, train: pd.DataFrame) -> FeaturePipeline:
        """Learn encoders from the training split (output of the batch feature stage)."""
        self.vocab.fit(train, CATEGORICAL_COLS)
        self.freq.fit(train, FREQUENCY_COLS)
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build the model matrix with a fixed column order."""
        if not self._fitted:
            raise RuntimeError("FeaturePipeline must be fitted before transform().")
        passthrough = df[[*NUMERIC_COLS, *DERIVED_NUMERIC, *AGGREGATE_FEATURES]].astype("float64")
        out = pd.concat([passthrough, self.freq.transform(df), self.vocab.transform(df)], axis=1)
        return out[self.feature_names]

    def save(self, path: Path) -> None:
        """Persist fitted state as human-readable JSON."""
        state: dict[str, Any] = {"vocab": self.vocab.to_dict(), "freq": self.freq.to_dict()}
        path.write_text(json.dumps(state))

    @classmethod
    def load(cls, path: Path) -> FeaturePipeline:
        """Restore a pipeline saved by :meth:`save`."""
        state = json.loads(path.read_text())
        pipe = cls()
        pipe.vocab = VocabularyEncoder.from_dict(state["vocab"])
        pipe.freq = FrequencyEncoder.from_dict(state["freq"])
        pipe._fitted = True
        return pipe
