"""Part A: Data cleaning, validation, outlier flagging, and imputation."""

from __future__ import annotations

import pandas as pd
import numpy as np
MISSING_TRACK_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def _missing_count(df: pd.DataFrame) -> int:
    """Total missing cells across the four tracked columns."""
    return int(df[MISSING_TRACK_COLS].isna().sum().sum())


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders keeping literal 'NA' as text until cleaning step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Apply the 4 required cleaning steps in order and return (cleaned_df, audit_log)."""
    log: list[dict] = []
    out = df.copy()

    log.append({
        "step": "Raw data",
        "rows": len(out),
        "missing_cells": _missing_count(out),
        "notes": "Loaded with keep_default_na=False, na_values=['']",
    })

    # Cleaning step 1: remove exact duplicate rows, keeping first occurrence
    out = out.drop_duplicates(keep="first").reset_index(drop=True)
    log.append({
        "step": "Step 1: Remove exact duplicates",
        "rows": len(out),
        "missing_cells": _missing_count(out),
        "notes": "Dropped exact duplicate rows (keep='first')",
    })

    # Cleaning step 2: standardise strings and convert literal 'NA' in weather to NaN
    out["city"] = (
        out["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    out["weather"] = out["weather"].astype(str).str.strip().replace({"NA": np.nan, "nan": np.nan})
    log.append({
        "step": "Step 2: Standardise strings & weather NA",
        "rows": len(out),
        "missing_cells": _missing_count(out),
        "notes": "Trimmed/title-cased city, mapped Bangalore->Bengaluru, weather 'NA'->NaN",
    })

    # Cleaning step 3: correct types (order_value_inr -> float, order_ts -> datetime)
    out["order_value_inr"] = (
        out["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    ts_raw = out["order_ts"].astype(str).str.strip()
    iso_mask = ts_raw.str.match(r"^\d{4}-\d{2}-\d{2}")
    dmy_mask = ts_raw.str.match(r"^\d{2}/\d{2}/\d{4}")

    parsed_ts = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    parsed_ts.loc[iso_mask] = pd.to_datetime(ts_raw.loc[iso_mask], format="%Y-%m-%d %H:%M")
    parsed_ts.loc[dmy_mask] = pd.to_datetime(ts_raw.loc[dmy_mask], format="%d/%m/%Y %H:%M")
    out["order_ts"] = parsed_ts

    # Ensure numeric columns have numeric dtypes
    for col in ["items", "distance_km", "prep_time_min", "rider_load", "delivery_time_min"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    log.append({
        "step": "Step 3: Correct types",
        "rows": len(out),
        "missing_cells": _missing_count(out),
        "notes": "Parsed order_value_inr to float and order_ts with explicit ISO/DMY formats",
    })

    # Cleaning step 4: remove impossible values (items == 0 or distance_km < 0)
    # Keep rows where distance_km is NaN intact for later imputation
    valid_mask = (out["items"] != 0) & ~(out["distance_km"] < 0)
    out = out.loc[valid_mask].reset_index(drop=True)
    log.append({
        "step": "Step 4: Remove impossible values",
        "rows": len(out),
        "missing_cells": _missing_count(out),
        "notes": "Removed rows with items == 0 or distance_km < 0",
    })

    return out, log


def assert_clean_orders(df: pd.DataFrame) -> None:
    """Fail-loudly assertions required after cleaning."""
    assert df.duplicated().sum() == 0, "Duplicate rows remain after cleaning."
    assert set(df["city"].unique()) == EXPECTED_CITIES, (
        f"Unexpected city values: {set(df['city'].unique())}"
    )
    assert (df["items"] >= 1).all(), "Found rows with items < 1."
    assert (df["distance_km"].dropna() > 0).all(), "Found non-positive distance_km values."
    assert df["order_ts"].notna().all(), "Found unparsed (NaT) order_ts values."
    min_ts = pd.Timestamp("2026-01-01 00:00")
    max_ts = pd.Timestamp("2026-04-30 23:59")
    assert ((df["order_ts"] >= min_ts) & (df["order_ts"] <= max_ts)).all(), (
        "Found order_ts outside 2026-01-01 00:00 to 2026-04-30 23:59."
    )
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric."


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Flag IQR outliers on order_value_inr using training-set fences only."""
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower) | (train_out["order_value_inr"] > upper)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower) | (test_out["order_value_inr"] > upper)
    ).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "train_flagged": int(train_out["is_value_outlier"].sum()),
        "test_flagged": int(test_out["is_value_outlier"].sum()),
    }
    return train_out, test_out, stats


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Impute numeric medians and weather mode learned from train only."""
    train_imp = train.copy()
    test_imp = test.copy()

    numeric_cols = ["distance_km", "prep_time_min", "rider_load"]
    learned_values: dict[str, float | str] = {}

    for col in numeric_cols:
        med = float(train_imp[col].median())
        learned_values[col] = med
        train_imp[col] = train_imp[col].fillna(med)
        test_imp[col] = test_imp[col].fillna(med)

    weather_mode = str(train_imp["weather"].mode(dropna=True).iloc[0])
    learned_values["weather"] = weather_mode
    train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
    test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imputed."
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imputed."

    return train_imp, test_imp, learned_values