"""Shared feature engineering and preprocessing for ETA models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "order_hour",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
    "is_late_night",
    "value_per_item",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
]


class OrderFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive deterministic temporal and basket features without data leakage."""

    def fit(self, X: pd.DataFrame, y=None) -> OrderFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        if "order_ts" in df.columns:
            ts = pd.to_datetime(df["order_ts"], errors="coerce")
            df["order_hour"] = ts.dt.hour.fillna(19).astype(float)
            df["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(float)
        else:
            df["order_hour"] = (
                pd.to_numeric(df.get("order_hour", 19), errors="coerce")
                .fillna(19)
                .astype(float)
            )
            df["day_of_week"] = (
                pd.to_numeric(df.get("day_of_week", 0), errors="coerce")
                .fillna(0)
                .astype(float)
            )

        df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)
        df["is_peak_hour"] = (
            (df["order_hour"] >= 19) & (df["order_hour"] <= 21)
        ).astype(float)
        df["is_late_night"] = (df["order_hour"] >= 22).astype(float)

        items_safe = pd.to_numeric(df["items"], errors="coerce").replace(0, np.nan)
        val_num = pd.to_numeric(df["order_value_inr"], errors="coerce")
        df["value_per_item"] = val_num / items_safe

        if "weather" in df.columns:
            df["weather"] = df["weather"].replace({"NA": np.nan, "": np.nan})

        return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a ColumnTransformer that imputes inside cross-validation folds."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
