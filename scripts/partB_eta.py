"""Part B, Stage 1: Delivery-Time (ETA) Regression Pipeline, SHAP, and Report."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.features import OrderFeatureEngineer, build_preprocessor

SEED = 42
TARGET = "delivery_time_min"
MODEL_PATH = "models/eta_pipeline.joblib"
LOG_PATH = "experiments/experiment_log.csv"
REPORT_PATH = "reports/partB_eta_model.md"


def df_to_md_table(df: pd.DataFrame, index: bool = False) -> str:
    work = df.reset_index() if index else df.copy()
    headers = [str(c) for c in work.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in work.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_candidates() -> dict[str, Pipeline]:
    """Return candidate ETA pipelines (imputation happens inside CV folds)."""
    return {
        "dummy_mean": Pipeline([
            ("fe", OrderFeatureEngineer()),
            ("prep", build_preprocessor(scale_numeric=True)),
            ("model", DummyRegressor(strategy="mean")),
        ]),
        "ridge_l2": Pipeline([
            ("fe", OrderFeatureEngineer()),
            ("prep", build_preprocessor(scale_numeric=True)),
            ("model", Ridge(alpha=1.0, random_state=SEED)),
        ]),
        "random_forest": Pipeline([
            ("fe", OrderFeatureEngineer()),
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                random_state=SEED,
                n_jobs=-1,
            )),
        ]),
        "xgboost": Pipeline([
            ("fe", OrderFeatureEngineer()),
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", XGBRegressor(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=SEED,
                n_jobs=-1,
            )),
        ]),
    }


def log_experiments(rows: list[dict]) -> None:
    os.makedirs("experiments", exist_ok=True)
    new_df = pd.DataFrame(rows)
    if os.path.exists(LOG_PATH):
        old_df = pd.read_csv(LOG_PATH)
        # Replace previous partB_eta entries so reruns stay clean
        old_df = old_df[old_df["stage"] != "partB_eta"]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df.to_csv(LOG_PATH, index=False)


def compute_shap_summary(best_pipe: Pipeline, X_test: pd.DataFrame) -> pd.DataFrame:
    """Compute mean |SHAP| values on a 500-row sample of X_test."""
    sample_df = X_test.sample(n=min(500, len(X_test)), random_state=SEED)
    fe_out = best_pipe.named_steps["fe"].transform(sample_df)
    X_proc = best_pipe.named_steps["prep"].transform(fe_out)
    feature_names = best_pipe.named_steps["prep"].get_feature_names_out()
    model = best_pipe.named_steps["model"]

    if isinstance(model, (XGBRegressor, RandomForestRegressor)):
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_proc)
    else:
        explainer = shap.LinearExplainer(model, X_proc)
        shap_vals = explainer.shap_values(X_proc)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_df = (
        pd.DataFrame({
            "feature": [f.replace("num__", "").replace("cat__", "") for f in feature_names],
            "mean_abs_shap_min": mean_abs_shap,
        })
        .sort_values("mean_abs_shap_min", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    return shap_df


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # Load un-imputed Part A splits so imputation occurs strictly inside CV
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].to_numpy(dtype=float)
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].to_numpy(dtype=float)

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = build_candidates()

    cv_results: list[dict] = []
    exp_rows: list[dict] = []
    ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for name, pipe in candidates.items():
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
                "r2": "r2",
            },
            n_jobs=-1,
        )
        cv_rmse = float(-scores["test_rmse"].mean())
        cv_rmse_std = float(scores["test_rmse"].std())
        cv_mae = float(-scores["test_mae"].mean())
        cv_r2 = float(scores["test_r2"].mean())

        cv_results.append({
            "model": name,
            "cv_rmse": cv_rmse,
            "cv_rmse_std": cv_rmse_std,
            "cv_mae": cv_mae,
            "cv_r2": cv_r2,
        })
        exp_rows.append({
            "timestamp_utc": ts_now,
            "stage": "partB_eta",
            "model": name,
            "cv_primary_metric": round(cv_rmse, 4),
            "cv_secondary_metric": round(cv_mae, 4),
            "cv_r2_or_auc": round(cv_r2, 4),
            "notes": "5-fold CV on data/train.csv (in-fold imputation)",
        })

    cv_df = pd.DataFrame(cv_results).sort_values("cv_rmse", ascending=True).reset_index(drop=True)
    best_name = str(cv_df.loc[0, "model"])
    best_pipe = candidates[best_name]

    # Refit best pipeline on full training set and evaluate on held-out test set
    best_pipe.fit(X_train, y_train)
    y_pred = best_pipe.predict(X_test)

    test_rmse = float(root_mean_squared_error(y_test, y_pred))
    test_mae = float(mean_absolute_error(y_test, y_pred))
    test_r2 = float(r2_score(y_test, y_pred))
    abs_err = np.abs(y_test - y_pred)
    within_5 = float((abs_err <= 5.0).mean() * 100.0)
    within_10 = float((abs_err <= 10.0).mean() * 100.0)

    # Save compressed pipeline and verify < 25 MB constraint
    joblib.dump(best_pipe, MODEL_PATH, compress=3)
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    assert size_mb < 25.0, f"Model file exceeds 25 MB limit: {size_mb:.2f} MB"

    # Log final test metrics
    exp_rows.append({
        "timestamp_utc": ts_now,
        "stage": "partB_eta",
        "model": f"{best_name}_test",
        "cv_primary_metric": round(test_rmse, 4),
        "cv_secondary_metric": round(test_mae, 4),
        "cv_r2_or_auc": round(test_r2, 4),
        "notes": f"Held-out test evaluation; saved to {MODEL_PATH} ({size_mb:.2f} MB)",
    })
    log_experiments(exp_rows)

    # SHAP feature attributions
    shap_df = compute_shap_summary(best_pipe, X_test)

    # Subgroup residual diagnostics on test set
    diag_df = test_df[["city", "weather"]].copy()
    diag_df["weather"] = diag_df["weather"].fillna("missing")
    diag_df["actual"] = y_test
    diag_df["pred"] = y_pred
    diag_df["residual"] = y_test - y_pred
    diag_df["abs_err"] = np.abs(diag_df["residual"])

    weather_diag = (
        diag_df.groupby("weather", as_index=False)
        .agg(
            n=("actual", "count"),
            mae=("abs_err", "mean"),
            mean_bias=("residual", "mean"),
        )
        .sort_values("weather")
    )
    city_diag = (
        diag_df.groupby("city", as_index=False)
        .agg(
            n=("actual", "count"),
            mae=("abs_err", "mean"),
            mean_bias=("residual", "mean"),
        )
        .sort_values("city")
    )

    # Write Markdown report
    report = f"""# Part B, Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Setup & Leakage Prevention

- **Dataset:** `data/train.csv` (n = {len(train_df)}) and `data/test.csv` (n = {len(test_df)}) from Part A.
- **In-fold preprocessing:** Numeric medians and categorical modes are fitted strictly inside each 5-fold cross-validation split (`seed = 42`) via `sklearn.pipeline.Pipeline`.
- **Excluded columns:** `order_id`, `customer_id`, `restaurant_id`, `cancelled` (Stage 2 target), `refund_issued` (post-outcome leaky feature), and `is_value_outlier`.
- **Engineered features (`src/features.py`):** `order_hour`, `day_of_week`, `is_weekend`, `is_peak_hour` (19:00–21:59), `is_late_night` (22:00+), and `value_per_item`.

## 2. 5-Fold Cross-Validation Model Comparison

{df_to_md_table(cv_df)}

- **Selected model:** `{best_name}` (lowest 5-fold CV RMSE = {cv_df.loc[0, 'cv_rmse']:.4f} min).

## 3. Held-Out Test Set Performance (`data/test.csv`)

| Metric | Value |
|---|---|
| Test RMSE | {test_rmse:.4f} min |
| Test MAE | {test_mae:.4f} min |
| Test R² | {test_r2:.4f} |
| Predictions within ±5 min | {within_5:.2f}% |
| Predictions within ±10 min | {within_10:.2f}% |
| Saved artifact | `{MODEL_PATH}` ({size_mb:.2f} MB) |

## 4. SHAP Feature Importance (Top 10, 500-Row Test Sample)

{df_to_md_table(shap_df)}

## 5. Residual Diagnostics by Weather and City

### By Weather
{df_to_md_table(weather_diag)}

### By City
{df_to_md_table(city_diag)}
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part B Stage 1 complete | best={best_name} | "
        f"test_rmse={test_rmse:.4f} | test_mae={test_mae:.4f} | "
        f"test_r2={test_r2:.4f} | artifact={size_mb:.2f}MB"
    )


if __name__ == "__main__":
    main()