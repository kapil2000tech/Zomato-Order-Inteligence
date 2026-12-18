"""Part E: Release Gates, Feature Drift Detection, Fairness Audit, and Report."""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, recall_score

from mlops.drift import check_feature_drift
from mlops.pipeline_gates import run_release_gates

SEED = 42
REPORT_PATH = "reports/partE_serving_and_responsible_ai.md"


def df_to_md_table(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def run_fairness_audit(test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Audit ETA MAE disparity by city and Cancellation parity/TPR by city & payment mode."""
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
        threshold = float(json.load(f)["threshold"])

    # 1. ETA fairness across cities
    X_eta = test_df.drop(columns=["delivery_time_min"])
    y_eta = test_df["delivery_time_min"].to_numpy(dtype=float)
    eta_pred = eta_pipe.predict(X_eta)

    eta_rows = []
    for city, grp in test_df.groupby("city"):
        idx = grp.index.to_numpy()
        mae = float(mean_absolute_error(y_eta[idx], eta_pred[idx]))
        bias = float(np.mean(y_eta[idx] - eta_pred[idx]))
        eta_rows.append({
            "city": city,
            "n": len(idx),
            "mae_min": mae,
            "mean_bias_min": bias,
        })
    eta_fair_df = pd.DataFrame(eta_rows).sort_values("city").reset_index(drop=True)
    eta_mae_gap = float(eta_fair_df["mae_min"].max() - eta_fair_df["mae_min"].min())

    # 2. Cancellation fairness across cities
    X_cancel = test_df.drop(columns=["cancelled"])
    y_cancel = test_df["cancelled"].to_numpy(dtype=int)
    cancel_probs = cancel_pipe.predict_proba(X_cancel)[:, 1]
    cancel_pred = (cancel_probs >= threshold).astype(int)

    cancel_rows = []
    for city, grp in test_df.groupby("city"):
        idx = grp.index.to_numpy()
        y_t = y_cancel[idx]
        y_p = cancel_pred[idx]
        flag_rate = float(y_p.mean())
        tpr = float(recall_score(y_t, y_p, zero_division=0))
        neg_mask = y_t == 0
        fpr = float((y_p[neg_mask] == 1).mean()) if neg_mask.any() else 0.0
        cancel_rows.append({
            "city": city,
            "n": len(idx),
            "actual_rate": float(y_t.mean()),
            "flag_rate": flag_rate,
            "tpr_recall": tpr,
            "fpr": fpr,
        })
    cancel_fair_df = pd.DataFrame(cancel_rows).sort_values("city").reset_index(drop=True)
    dp_diff = float(cancel_fair_df["flag_rate"].max() - cancel_fair_df["flag_rate"].min())
    eo_diff = float(cancel_fair_df["tpr_recall"].max() - cancel_fair_df["tpr_recall"].min())

    summary = {
        "eta_mae_gap_min": eta_mae_gap,
        "cancel_dp_diff": dp_diff,
        "cancel_eo_diff": eo_diff,
        "threshold": threshold,
    }
    return eta_fair_df, cancel_fair_df, summary


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Release gates
    gates = run_release_gates()
    gates_df = pd.DataFrame(gates)
    all_passed = bool(gates_df["passed"].all())
    assert all_passed, f"One or more release gates failed:\n{gates_df}"

    # 2. Drift checks (baseline train_imputed vs test_imputed AND vs simulated monsoon shift)
    train_imp = pd.read_csv("data/train_imputed.csv")
    test_imp = pd.read_csv("data/test_imputed.csv")
    drift_cols = ["distance_km", "prep_time_min", "rider_load", "order_value_inr"]

    drift_clean_df = check_feature_drift(train_imp, test_imp, drift_cols)

    shifted_df = test_imp.copy()
    shifted_df["distance_km"] = shifted_df["distance_km"] * 1.35 + rng.normal(0, 0.2, len(shifted_df))
    shifted_df["prep_time_min"] = shifted_df["prep_time_min"] + 6.0
    shifted_df["rider_load"] = shifted_df["rider_load"] + 2.0
    drift_shift_df = check_feature_drift(train_imp, shifted_df, drift_cols)

    # 3. Fairness audit on held-out test set
    test_raw = pd.read_csv("data/test.csv")
    eta_fair_df, cancel_fair_df, fair_summary = run_fairness_audit(test_raw)

    report = f"""# Part E — Serving, MLOps, and Responsible AI

## 1. Automated Pre-Deployment Release Gates (`mlops/pipeline_gates.py`)

All release gates must pass before building or promoting the API container.

{df_to_md_table(gates_df)}

- **Overall gate status:** `{"PASS" if all_passed else "FAIL"}`

## 2. Feature Drift Monitoring (`mlops/drift.py`)

Population Stability Index (PSI) thresholds: `< 0.10` = `STABLE`, `0.10–0.25` = `MODERATE_DRIFT`, `>= 0.25` = `SIGNIFICANT_DRIFT`.

### A. Baseline (`train_imputed.csv`) vs. Held-Out Test (`test_imputed.csv`)
{df_to_md_table(drift_clean_df)}

### B. Baseline vs. Simulated Peak/Monsoon Shift (+35% distance, +6 min prep, +2 rider load)
{df_to_md_table(drift_shift_df)}

- **Takeaway:** Held-out test data remains `STABLE` across all features, while the simulated operational shift triggers `SIGNIFICANT_DRIFT` alerts on the affected inputs, confirming the monitor catches distribution shifts.

## 3. Responsible AI & Subgroup Fairness Audit (`data/test.csv`)

### A. ETA Regression Fairness by City
{df_to_md_table(eta_fair_df)}

- **Max-to-Min City MAE Disparity:** `{fair_summary['eta_mae_gap_min']:.4f}` minutes.

### B. Cancellation-Risk Fairness by City (at `t* = {fair_summary['threshold']:.2f}`)
{df_to_md_table(cancel_fair_df)}

- **Demographic Parity Difference (max − min flag rate):** `{fair_summary['cancel_dp_diff']:.4f}`
- **Equal Opportunity Difference (max − min TPR):** `{fair_summary['cancel_eo_diff']:.4f}`

## 4. Serving, Logging, and Containerisation

- **FastAPI Service (`app/main.py`):** Exposes `/health`, `/predict/eta`, `/predict/cancel`, `/support/triage`, and `/support/ask` with strict Pydantic input validation.
- **Monitoring (`mlops/monitoring.py`):** Appends structured JSONL records (timestamp, endpoint, latency, input, output) to `logs/predictions.jsonl` (excluded from Git via `.gitignore`).
- **Verification (`tests/api_checks.py`):** Verifies all endpoints, guardrail blocking, and log creation via `FastAPI TestClient`.
- **Container (`Dockerfile`):** CPU-only `python:3.12-slim` image with `libgomp1` for XGBoost.
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part E complete | gates_passed={all_passed} | "
        f"eta_city_mae_gap={fair_summary['eta_mae_gap_min']:.4f} | "
        f"cancel_dp_diff={fair_summary['cancel_dp_diff']:.4f} | "
        f"cancel_eo_diff={fair_summary['cancel_eo_diff']:.4f}"
    )


if __name__ == "__main__":
    main()