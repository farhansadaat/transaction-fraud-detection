"""Request/response models for the scoring API.

Field names deliberately match the IEEE-CIS column names, so the API contract maps
one-to-one onto the features the model was trained and evaluated on.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

_COUNT = Field(default=None, ge=0, description="Vesta count feature (non-negative)")
_DAYS = Field(default=None, description="Vesta time-delta feature, in days")
_STR = Field(default=None, max_length=100)

EXAMPLE_TRANSACTION: dict[str, JsonValue] = {
    "TransactionID": 3663549,
    "TransactionDT": 18403224,
    "TransactionAmt": 31.95,
    "ProductCD": "W",
    "card1": 10409,
    "card2": 111.0,
    "card3": 150.0,
    "card4": "visa",
    "card5": 226.0,
    "card6": "debit",
    "addr1": 170.0,
    "addr2": 87.0,
    "P_emaildomain": "gmail.com",
    "C1": 6.0,
    "C2": 6.0,
    "C13": 115.0,
    "C14": 6.0,
    "D1": 419.0,
    "D15": 419.0,
    "M4": "M0",
    "M6": "F",
}


class Transaction(BaseModel):
    """One transaction to score. Only time, amount, product, and card1 are required."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_TRANSACTION})

    TransactionID: int | None = Field(default=None, description="Echoed back; not a feature")
    TransactionDT: float = Field(ge=0, description="Seconds since the dataset reference time")
    TransactionAmt: float = Field(gt=0, le=1_000_000, description="Amount in USD")
    ProductCD: Literal["W", "C", "R", "H", "S"]
    card1: int = Field(ge=0, description="Card identifier (anonymized)")
    card2: float | None = None
    card3: float | None = None
    card4: str | None = _STR
    card5: float | None = None
    card6: str | None = _STR
    addr1: float | None = None
    addr2: float | None = None
    dist1: float | None = Field(default=None, ge=0)
    P_emaildomain: str | None = _STR
    R_emaildomain: str | None = _STR
    C1: float | None = _COUNT
    C2: float | None = _COUNT
    C3: float | None = _COUNT
    C4: float | None = _COUNT
    C5: float | None = _COUNT
    C6: float | None = _COUNT
    C7: float | None = _COUNT
    C8: float | None = _COUNT
    C9: float | None = _COUNT
    C10: float | None = _COUNT
    C11: float | None = _COUNT
    C12: float | None = _COUNT
    C13: float | None = _COUNT
    C14: float | None = _COUNT
    D1: float | None = _DAYS
    D2: float | None = _DAYS
    D3: float | None = _DAYS
    D4: float | None = _DAYS
    D10: float | None = _DAYS
    D15: float | None = _DAYS
    M4: str | None = _STR
    M5: str | None = _STR
    M6: str | None = _STR
    DeviceType: Literal["desktop", "mobile"] | None = None
    has_identity: bool = False


class BatchRequest(BaseModel):
    """Up to 1,000 transactions scored in one call."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[Transaction] = Field(min_length=1, max_length=1_000)


class FeatureContributionOut(BaseModel):
    feature: str
    value: str | float | None
    contribution: float = Field(description="SHAP value in log-odds; > 0 pushes towards fraud")


class PredictionOut(BaseModel):
    transaction_id: int | None
    fraud_probability: float = Field(ge=0, le=1)
    decision: Literal["flag", "approve"]
    threshold: float
    top_features: list[FeatureContributionOut]


class BatchPredictionOut(BaseModel):
    predictions: list[PredictionOut]


class HealthOut(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_name: str | None = None
    threshold: float | None = None
