"""Tests for row features, point-in-time aggregates, encoders, and the full pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud.features.aggregates import (
    AGGREGATE_FEATURES,
    EntityStateStore,
    add_entity_aggregates,
)
from fraud.features.encoding import OTHER, FrequencyEncoder, VocabularyEncoder
from fraud.features.pipeline import FeaturePipeline, add_stateless_and_history_features
from fraud.features.row import add_row_features


def _tiny() -> pd.DataFrame:
    """Three transactions on one card, one on another, deliberately out of time order."""
    return pd.DataFrame(
        {
            "TransactionID": [4, 1, 3, 2],
            "TransactionDT": [86_400 * 2 + 7_200, 86_400, 86_400 + 600, 86_400 + 60],
            "TransactionAmt": [30.0, 10.0, 20.5, 99.0],
            "card1": [111, 111, 111, 222],
            "addr1": [5.0, 5.0, 5.0, np.nan],
            "D1": [2.0, 1.0, 1.0, 0.0],
        }
    )


# --- row features ---------------------------------------------------------------


def test_row_features_time_and_amount() -> None:
    out = add_row_features(_tiny())
    first = out.loc[out["TransactionID"] == 1].iloc[0]
    assert first["hour"] == 0
    assert first["amt_cents"] == 0.0
    assert out.loc[out["TransactionID"] == 3, "amt_cents"].iloc[0] == pytest.approx(0.5)
    assert out.loc[out["TransactionID"] == 4, "hour"].iloc[0] == 2


def test_uid_is_stable_for_the_same_card_across_days() -> None:
    out = add_row_features(_tiny())
    card = out[out["card1"] == 111]
    # day - D1 is constant (first-use day = 0) for the same card on different days.
    assert (card["uid"] == card["uid"].iloc[0]).all()
    assert out.loc[out["card1"] == 222, "uid"].iloc[0] == "222_NA_1"


# --- point-in-time aggregates --------------------------------------------------------


def test_aggregates_use_only_past_transactions() -> None:
    out = add_entity_aggregates(add_row_features(_tiny())).set_index("TransactionID")
    # TransactionID 1 is the card's first transaction: no history at all.
    assert out.loc[1, "card1_prior_count"] == 0
    assert np.isnan(out.loc[1, "card1_prior_amt_mean"])
    assert np.isnan(out.loc[1, "card1_secs_since_prev"])
    # TransactionID 4 is the third: prior mean of 10.0 and 20.5, never its own 30.0.
    assert out.loc[4, "card1_prior_count"] == 2
    assert out.loc[4, "card1_prior_amt_mean"] == pytest.approx(15.25)
    assert out.loc[4, "card1_amt_to_prior_mean"] == pytest.approx(30.0 / 15.25)
    assert out.loc[4, "card1_secs_since_prev"] == 86_400 * 2 + 7_200 - (86_400 + 600)


def test_aggregates_preserve_input_row_order() -> None:
    df = _tiny()
    out = add_entity_aggregates(add_row_features(df))
    assert out["TransactionID"].tolist() == df["TransactionID"].tolist()


def test_future_rows_do_not_change_past_features(synthetic_df: pd.DataFrame) -> None:
    base = add_row_features(synthetic_df)
    full = add_entity_aggregates(base)
    truncated = add_entity_aggregates(base.iloc[:1_000])
    pd.testing.assert_frame_equal(
        full.iloc[:1_000][list(AGGREGATE_FEATURES)], truncated[list(AGGREGATE_FEATURES)]
    )


def test_online_store_matches_batch_aggregates(synthetic_df: pd.DataFrame) -> None:
    """Training/serving parity: streaming one row at a time == vectorized batch."""
    base = add_row_features(synthetic_df).sort_values(["TransactionDT", "TransactionID"])
    batch = add_entity_aggregates(base)
    store = EntityStateStore()
    online_rows = []
    for _, row in base.iterrows():
        online_rows.append(store.features_for(row))
        store.update(row)
    online = pd.DataFrame(online_rows, index=base.index)
    pd.testing.assert_frame_equal(
        batch[list(AGGREGATE_FEATURES)], online[list(AGGREGATE_FEATURES)], check_dtype=False
    )


def test_snapshot_from_history_equals_streaming_and_roundtrips(
    synthetic_df: pd.DataFrame,
) -> None:
    base = add_row_features(synthetic_df)
    snap = EntityStateStore.from_history(base)
    streamed = EntityStateStore()
    for _, row in base.iterrows():
        streamed.update(row)
    probe = base.iloc[-1].copy()
    probe["TransactionDT"] += 3_600
    assert snap.features_for(probe) == pytest.approx(streamed.features_for(probe), nan_ok=True)

    restored = EntityStateStore.from_frames({e: snap.to_frame(e) for e in ("uid", "card1")})
    assert restored.features_for(probe) == pytest.approx(snap.features_for(probe), nan_ok=True)
    assert len(restored) == len(snap)


# --- encoders ------------------------------------------------------------------


def test_vocabulary_encoder_groups_rare_and_unseen_values() -> None:
    train = pd.DataFrame({"c": ["a"] * 5 + ["b"] * 2})
    enc = VocabularyEncoder(min_count=3).fit(train, ["c"])
    out = enc.transform(pd.DataFrame({"c": ["a", "b", "zzz", None]}))["c"]
    assert list(out.cat.categories) == ["a", OTHER]
    assert out.tolist()[:3] == ["a", OTHER, OTHER]
    assert pd.isna(out.iloc[3])


def test_frequency_encoder_unseen_is_zero_missing_is_nan() -> None:
    train = pd.DataFrame({"card1": [1, 1, 1, 2]})
    enc = FrequencyEncoder().fit(train, ["card1"])
    out = enc.transform(pd.DataFrame({"card1": [1.0, 2.0, 9.0, np.nan]}))["card1_freq"]
    assert out.iloc[:3].tolist() == [0.75, 0.25, 0.0]
    assert np.isnan(out.iloc[3])


# --- full pipeline -------------------------------------------------------------------


def test_pipeline_output_shape_types_and_persistence(
    synthetic_df: pd.DataFrame, tmp_path: Path
) -> None:
    feats = add_stateless_and_history_features(synthetic_df)
    train, test = feats.iloc[:1_500], feats.iloc[1_500:]
    pipe = FeaturePipeline(min_category_count=5).fit(train)
    X = pipe.transform(test)
    assert list(X.columns) == pipe.feature_names
    assert all(isinstance(X[c].dtype, pd.CategoricalDtype) for c in pipe.categorical_features)
    assert all(X[c].dtype == np.float64 for c in pipe.numeric_features)

    path = tmp_path / "pipe.json"
    pipe.save(path)
    pd.testing.assert_frame_equal(FeaturePipeline.load(path).transform(test), X)


def test_pipeline_requires_fit(synthetic_df: pd.DataFrame) -> None:
    with pytest.raises(RuntimeError, match="fitted"):
        FeaturePipeline().transform(synthetic_df)
