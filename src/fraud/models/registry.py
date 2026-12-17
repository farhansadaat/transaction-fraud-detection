"""Log the serving bundle to MLflow as a pyfunc model and register it.

Registering a *pyfunc* (not just the raw LightGBM booster) means the registry entry takes
raw transactions in and returns calibrated probabilities and decisions out: the full
feature pipeline, calibration, and threshold travel with the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.pyfunc.model import PythonModel
from mlflow.tracking import MlflowClient
from mlflow.types import ColSpec, Schema, TensorSpec

import fraud
from fraud.features.schema import CATEGORICAL_COLS, RAW_INPUT_COLS
from fraud.models.bundle import ModelBundle

CHAMPION_ALIAS = "champion"


class FraudPyfunc(PythonModel):
    """MLflow wrapper around :class:`ModelBundle`."""

    def load_context(self, context: Any) -> None:
        self.bundle = ModelBundle.load(Path(context.artifacts["bundle"]))

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.DataFrame:
        preds = self.bundle.predict(model_input)
        return pd.DataFrame(
            {
                "fraud_probability": [p.fraud_probability for p in preds],
                "decision": [p.decision for p in preds],
            }
        )


def input_signature() -> ModelSignature:
    """Explicit input schema: every raw field optional, numerics as double, categoricals as string.

    Inferring the schema from a few example rows would wrongly mark fields as required
    whenever the examples happen to have no missing values.
    """
    cols: list[ColSpec | TensorSpec] = [
        ColSpec("string" if c in CATEGORICAL_COLS else "double", c, required=False)
        for c in RAW_INPUT_COLS
    ]
    outputs = Schema([ColSpec("double", "fraud_probability"), ColSpec("string", "decision")])
    return ModelSignature(inputs=Schema(cols), outputs=outputs)


def log_and_register(bundle_dir: Path, registered_name: str, input_example: pd.DataFrame) -> str:
    """Log the bundle as a pyfunc model in the active run, register it, alias it champion.

    Returns:
        The registered model version (as a string).
    """
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=FraudPyfunc(),
        artifacts={"bundle": str(bundle_dir)},
        code_paths=[str(Path(fraud.__file__).parent)],
        pip_requirements=["lightgbm", "pandas", "numpy", "pyarrow", "scikit-learn", "pydantic"],
        signature=input_signature(),
        input_example=input_example,
        registered_model_name=registered_name,
    )
    version = str(info.registered_model_version)
    MlflowClient().set_registered_model_alias(registered_name, CHAMPION_ALIAS, version)
    return version
