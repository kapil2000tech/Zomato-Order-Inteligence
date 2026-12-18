"""Part E: Automated pre-deployment release gates for ETA and Cancellation models."""

from __future__ import annotations

import json
import os

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

ETA_MODEL_PATH = "models/eta_pipeline.joblib"
CANCEL_MODEL_PATH = "models/cancel_pipeline.joblib"
CANCEL_THRESH_PATH = "models/cancel_threshold.json"
TEST_DATA_PATH = "data/test.csv"

MAX_ARTIFACT_MB = 25.0
MAX_ETA_RMSE = 8.0
MIN_CANCEL_PR_AUC = 0.25


def run_release_gates() -> list[dict]:
    """Run all release gates and return a list of gate check results."""
    results: list[dict] = []

    # Gate 1: Artifact existence and size < 25 MB
    for path in [ETA_MODEL_PATH, CANCEL_MODEL_PATH, CANCEL_THRESH_PATH]:
        exists = os.path.exists(path)
        size_mb = os.path.getsize(path) / (1024 * 1024) if exists else -1.0
        passed = exists and size_mb < MAX_ARTIFACT_MB
        results.append({
            "gate": f"artifact_size:{os.path.basename(path)}",
            "metric": f"{size_mb:.2f} MB" if exists else "MISSING",
            "threshold": f"< {MAX_ARTIFACT_MB:.0f} MB",
            "passed": passed,
        })

    if not all(r["passed"] for r in results):
        return results

    test_df = pd.read_csv(TEST_DATA_PATH)

    # Gate 2: ETA test RMSE
    eta_pipe = joblib.load(ETA_MODEL_PATH)
    X_eta = test_df.drop(columns=["delivery_time_min"])
    y_eta = test_df["delivery_time_min"].to_numpy(dtype=float)
    eta_rmse = float(root_mean_squared_error(y_eta, eta_pipe.predict(X_eta)))
    results.append({
        "gate": "eta_test_rmse",
        "metric": f"{eta_rmse:.4f} min",
        "threshold": f"<= {MAX_ETA_RMSE:.2f} min",
        "passed": eta_rmse <= MAX_ETA_RMSE,
    })

    # Gate 3: Cancellation test PR-AUC
    cancel_pipe = joblib.load(CANCEL_MODEL_PATH)
    X_cancel = test_df.drop(columns=["cancelled"])
    y_cancel = test_df["cancelled"].to_numpy(dtype=int)
    cancel_probs = cancel_pipe.predict_proba(X_cancel)[:, 1]
    cancel_pr_auc = float(average_precision_score(y_cancel, cancel_probs))
    results.append({
        "gate": "cancel_test_pr_auc",
        "metric": f"{cancel_pr_auc:.4f}",
        "threshold": f">= {MIN_CANCEL_PR_AUC:.2f}",
        "passed": cancel_pr_auc >= MIN_CANCEL_PR_AUC,
    })

    # Gate 4: Threshold file validity
    with open(CANCEL_THRESH_PATH, "r", encoding="utf-8") as f:
        t_data = json.load(f)
    t_val = float(t_data.get("threshold", -1.0))
    results.append({
        "gate": "cancel_threshold_range",
        "metric": f"{t_val:.4f}",
        "threshold": "0.05 <= t <= 0.95",
        "passed": 0.05 <= t_val <= 0.95,
    })

    return results