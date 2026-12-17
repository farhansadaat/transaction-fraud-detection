"""Point-in-time behavioural aggregates per entity (card account, card number).

"Point-in-time" means each transaction's features only use transactions that happened
*before* it. Using an entity's full-history statistics (including the future) is a classic
leak: the model would learn from information it will never have at decision time.

There are two implementations of the same logic:

* :func:`add_entity_aggregates` - vectorized, for building training data in batch.
* :class:`EntityStateStore` - per-entity running state, for scoring one transaction at a
  time in the API (an in-memory stand-in for an online feature store).

``tests/unit/test_aggregates.py`` checks the two produce identical values, which guards
against training/serving skew.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from fraud.features.encoding import as_str
from fraud.features.schema import AMOUNT_COL, ID_COL, TIME_COL

ENTITY_COLS: tuple[str, ...] = ("uid", "card1")
_AGG_SUFFIXES: tuple[str, ...] = (
    "prior_count",
    "prior_amt_mean",
    "amt_to_prior_mean",
    "secs_since_prev",
)
AGGREGATE_FEATURES: tuple[str, ...] = tuple(f"{e}_{s}" for e in ENTITY_COLS for s in _AGG_SUFFIXES)


def _entity_key(s: pd.Series) -> pd.Series:
    """Normalize entity values to strings so batch and online lookups agree."""
    return as_str(s).fillna("NA")


def add_entity_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Add point-in-time aggregates for each entity in :data:`ENTITY_COLS`.

    Rows are processed in (time, TransactionID) order, so transactions with the same
    timestamp are ordered deterministically, matching the online store.

    Features per entity ``e``:
        e_prior_count: number of earlier transactions for this entity.
        e_prior_amt_mean: mean amount of those earlier transactions (NaN if none).
        e_amt_to_prior_mean: current amount / prior mean (spend unusual for this card?).
        e_secs_since_prev: seconds since the entity's previous transaction (velocity).

    Returns:
        A copy of ``df`` (original row order preserved) with the new columns.
    """
    order = df.sort_values([TIME_COL, ID_COL], kind="stable").index
    work = df.loc[order]
    amt = work[AMOUNT_COL].astype("float64")
    t = work[TIME_COL].astype("float64")
    new_cols: dict[str, pd.Series] = {}
    for entity in ENTITY_COLS:
        key = _entity_key(work[entity])
        grouped_amt = amt.groupby(key, sort=False)
        count = grouped_amt.cumcount().astype("float64")
        prior_sum = grouped_amt.cumsum() - amt
        prior_mean = (prior_sum / count).where(count > 0)
        new_cols[f"{entity}_prior_count"] = count
        new_cols[f"{entity}_prior_amt_mean"] = prior_mean
        new_cols[f"{entity}_amt_to_prior_mean"] = amt / prior_mean
        new_cols[f"{entity}_secs_since_prev"] = t - t.groupby(key, sort=False).shift(1)
    aggs = pd.DataFrame(new_cols, index=work.index).reindex(df.index)
    return pd.concat([df, aggs], axis=1)


@dataclass
class EntityState:
    """Running totals for one entity: enough to compute every aggregate exactly."""

    count: int = 0
    amt_sum: float = 0.0
    last_time: float = float("nan")


class EntityStateStore:
    """In-memory per-entity state used to compute aggregates for live transactions.

    In production this would be a low-latency key-value store (e.g. Redis) updated by a
    stream of transactions; here it is a dict snapshot built from historical data.
    """

    def __init__(self) -> None:
        self._state: dict[str, dict[str, EntityState]] = {e: {} for e in ENTITY_COLS}

    def features_for(self, row: pd.Series) -> dict[str, float]:
        """Compute aggregate features for one transaction from current state (read-only)."""
        amt = float(row[AMOUNT_COL])
        t = float(row[TIME_COL])
        feats: dict[str, float] = {}
        for entity in ENTITY_COLS:
            st = self._state[entity].get(self._key(row[entity]), EntityState())
            mean = st.amt_sum / st.count if st.count else float("nan")
            feats[f"{entity}_prior_count"] = float(st.count)
            feats[f"{entity}_prior_amt_mean"] = mean
            feats[f"{entity}_amt_to_prior_mean"] = amt / mean if st.count else float("nan")
            feats[f"{entity}_secs_since_prev"] = t - st.last_time
        return feats

    def update(self, row: pd.Series) -> None:
        """Fold one transaction into the running state."""
        for entity in ENTITY_COLS:
            st = self._state[entity].setdefault(self._key(row[entity]), EntityState())
            st.count += 1
            st.amt_sum += float(row[AMOUNT_COL])
            st.last_time = float(row[TIME_COL])

    def to_frame(self, entity: str) -> pd.DataFrame:
        """Return state for one entity as a DataFrame (used for persistence)."""
        records = [
            {"key": k, "count": s.count, "amt_sum": s.amt_sum, "last_time": s.last_time}
            for k, s in self._state[entity].items()
        ]
        return pd.DataFrame(records, columns=["key", "count", "amt_sum", "last_time"])

    @classmethod
    def from_history(cls, df: pd.DataFrame) -> EntityStateStore:
        """Build the end-of-history snapshot from past transactions (vectorized)."""
        store = cls()
        amt = df[AMOUNT_COL].astype("float64")
        t = df[TIME_COL].astype("float64")
        for entity in ENTITY_COLS:
            key = _entity_key(df[entity])
            g = pd.DataFrame({"amt": amt, "t": t}).groupby(key, sort=False)
            summary = g.agg(count=("amt", "size"), amt_sum=("amt", "sum"), last_time=("t", "max"))
            store._state[entity] = {
                str(k): EntityState(int(c), float(s), float(lt))
                for k, c, s, lt in zip(
                    summary.index,
                    summary["count"],
                    summary["amt_sum"],
                    summary["last_time"],
                    strict=True,
                )
            }
        return store

    @classmethod
    def from_frames(cls, frames: dict[str, pd.DataFrame]) -> EntityStateStore:
        """Rebuild a store from :meth:`to_frame` outputs."""
        store = cls()
        for entity, frame in frames.items():
            store._state[entity] = {
                str(k): EntityState(int(c), float(s), float(lt))
                for k, c, s, lt in frame[["key", "count", "amt_sum", "last_time"]].itertuples(
                    index=False
                )
            }
        return store

    @staticmethod
    def _key(value: Any) -> str:
        key = _entity_key(pd.Series([value]))
        return str(key.iloc[0])

    def __len__(self) -> int:
        return sum(len(v) for v in self._state.values())


__all__ = [
    "AGGREGATE_FEATURES",
    "ENTITY_COLS",
    "EntityState",
    "EntityStateStore",
    "add_entity_aggregates",
]
