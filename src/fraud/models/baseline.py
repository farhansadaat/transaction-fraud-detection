"""Logistic regression baseline.

A linear model is the honest yardstick: if gradient boosting can't clearly beat it, the
extra complexity isn't justified. Linear models need more preprocessing than trees:

* missing values imputed (median) plus a binary "was missing" indicator, because missingness
  itself is informative in this dataset;
* skewed numerics (amounts, counts) mapped to a normal shape with a quantile transform so a
  single coefficient per feature is meaningful;
* categoricals one-hot encoded.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, QuantileTransformer


def _categoricals_to_str(X: pd.DataFrame) -> pd.DataFrame:
    """Turn pandas Categoricals into plain strings with an explicit "missing" level."""
    return X.astype("object").fillna("missing").astype(str)


def make_logistic_regression(
    numeric: list[str],
    categorical: list[str],
    alpha: float,
    class_weight: str | None = "balanced",
    seed: int = 0,
) -> Pipeline:
    """Build an unfitted preprocessing + logistic-regression pipeline.

    Args:
        numeric: Numeric feature names.
        categorical: Categorical feature names.
        alpha: L2 regularization strength (larger = simpler model).
        class_weight: ``"balanced"`` up-weights fraud by (#legit / #fraud) in the loss.
        seed: Random seed for the quantile transformer's subsampling.
    """
    numeric_pipe = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed),
    )
    categorical_pipe = make_pipeline(
        FunctionTransformer(_categoricals_to_str, feature_names_out="one-to-one"),
        OneHotEncoder(handle_unknown="ignore", min_frequency=50),
    )
    pre = ColumnTransformer(
        [("num", numeric_pipe, numeric), ("cat", categorical_pipe, categorical)]
    )
    clf = LogisticRegression(alpha=alpha, class_weight=class_weight, max_iter=2000)
    return Pipeline([("pre", pre), ("clf", clf)])
