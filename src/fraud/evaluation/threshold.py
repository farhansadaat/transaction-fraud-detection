"""Choose the decision threshold by minimizing expected business cost.

Cost model (assumptions set in ``configs/config.yaml``, documented in the README):

* **Missed fraud (false negative)**: the merchant/issuer loses the transaction amount plus a
  fixed chargeback/handling fee.
* **False alarm (false positive)**: a fixed cost for manual review and customer friction
  (declined good customer, support contact, possible churn).
* Correctly blocked fraud and correctly approved legit transactions cost 0.

Because a missed fraud costs ``amount + fee`` while a false alarm costs a flat amount, the
cost-optimal threshold depends on the amount distribution, which F1 ignores entirely.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from fraud.config import CostConfig


@dataclass(frozen=True)
class CostCurve:
    """Total cost evaluated at each candidate threshold."""

    thresholds: NDArray[np.float64]
    costs: NDArray[np.float64]

    @property
    def best_threshold(self) -> float:
        return float(self.thresholds[int(np.argmin(self.costs))])

    @property
    def best_cost(self) -> float:
        return float(np.min(self.costs))


def total_cost(
    y_true: ArrayLike, scores: ArrayLike, amounts: ArrayLike, threshold: float, cost: CostConfig
) -> float:
    """Total business cost of flagging transactions with ``score >= threshold``."""
    y = np.asarray(y_true).astype(bool)
    flag = np.asarray(scores, dtype=float) >= threshold
    amt = np.asarray(amounts, dtype=float)
    missed = (~flag) & y
    false_alarm = flag & ~y
    return float(
        np.sum(amt[missed] + cost.chargeback_fee) + false_alarm.sum() * cost.false_positive_cost
    )


def cost_curve(
    y_true: ArrayLike,
    scores: ArrayLike,
    amounts: ArrayLike,
    cost: CostConfig,
    thresholds: ArrayLike | None = None,
) -> CostCurve:
    """Evaluate :func:`total_cost` over a threshold grid (default: 0.001..0.999)."""
    grid = (
        np.linspace(0.001, 0.999, 999)
        if thresholds is None
        else np.asarray(thresholds, dtype=float)
    )
    costs = np.array([total_cost(y_true, scores, amounts, float(t), cost) for t in grid])
    return CostCurve(thresholds=grid, costs=costs)


def baseline_costs(y_true: ArrayLike, amounts: ArrayLike, cost: CostConfig) -> dict[str, float]:
    """Reference costs: approve everything (no model) and block everything."""
    y = np.asarray(y_true).astype(bool)
    amt = np.asarray(amounts, dtype=float)
    return {
        "approve_all": float(np.sum(amt[y] + cost.chargeback_fee)),
        "block_all": float((~y).sum() * cost.false_positive_cost),
    }
