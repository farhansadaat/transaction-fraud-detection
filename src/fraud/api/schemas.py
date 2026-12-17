"""Request/response models for the scoring API.

Field names match the dataset's column names, so the API contract maps one-to-one onto
the features the model was trained and evaluated on.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

# V1-V28 are PCA components: roughly unit scale (largest |value| in the data is ~121).
# Generous bounds reject garbage (e.g. 1e30) without rejecting plausible outliers.
PcaComponent = Annotated[float, Field(ge=-1_000, le=1_000)]

# The dataset's last legitimate transaction, used as the documented example.
EXAMPLE_TRANSACTION: dict[str, JsonValue] = {
    "TransactionID": 284806,
    "Time": 172792.0,
    "Amount": 217.0,
    "V1": -0.533413,
    "V2": -0.189733,
    "V3": 0.703337,
    "V4": -0.506271,
    "V5": -0.012546,
    "V6": -0.649617,
    "V7": 1.577006,
    "V8": -0.41465,
    "V9": 0.48618,
    "V10": -0.915427,
    "V11": -1.040458,
    "V12": -0.031513,
    "V13": -0.188093,
    "V14": -0.084316,
    "V15": 0.041333,
    "V16": -0.30262,
    "V17": -0.660377,
    "V18": 0.16743,
    "V19": -0.256117,
    "V20": 0.382948,
    "V21": 0.261057,
    "V22": 0.643078,
    "V23": 0.376777,
    "V24": 0.008797,
    "V25": -0.473649,
    "V26": -0.818267,
    "V27": -0.002415,
    "V28": 0.013649,
}


class Transaction(BaseModel):
    """One transaction to score. All model inputs are required (the data has no gaps)."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={"example": EXAMPLE_TRANSACTION},
    )

    TransactionID: int | None = Field(default=None, description="Echoed back; not a feature")
    Time: float = Field(ge=0, description="Seconds since the reference time (start of the data)")
    Amount: float = Field(ge=0, le=1_000_000, description="Amount in EUR")
    V1: PcaComponent
    V2: PcaComponent
    V3: PcaComponent
    V4: PcaComponent
    V5: PcaComponent
    V6: PcaComponent
    V7: PcaComponent
    V8: PcaComponent
    V9: PcaComponent
    V10: PcaComponent
    V11: PcaComponent
    V12: PcaComponent
    V13: PcaComponent
    V14: PcaComponent
    V15: PcaComponent
    V16: PcaComponent
    V17: PcaComponent
    V18: PcaComponent
    V19: PcaComponent
    V20: PcaComponent
    V21: PcaComponent
    V22: PcaComponent
    V23: PcaComponent
    V24: PcaComponent
    V25: PcaComponent
    V26: PcaComponent
    V27: PcaComponent
    V28: PcaComponent


class BatchRequest(BaseModel):
    """Up to 1,000 transactions scored in one call."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[Transaction] = Field(min_length=1, max_length=1_000)


class FeatureContributionOut(BaseModel):
    feature: str
    value: float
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
