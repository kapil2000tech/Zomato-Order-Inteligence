"""Part B, Stage 2: Cancellation-Risk Classifier, Cost Thresholding, SHAP, and Report."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import OrderFeatureEngineer, build_preprocessor

SEED = 42
TARGET = "cancelled"
MODEL_PATH = "models/cancel_pipeline.joblib"
THRESH_PATH = "models/cancel_threshold.json"
LOG_PATH = "experiments/experiment_log.csv"
REPORT_PATH = "reports/partB_cancel_risk.md"

# Business cost assumptions (INR per order) — adjust if your brief specifies exact values
COST_FN_INR = 250.0  # Missed cancellation: wasted kitchen prep + rider dispatch
COST_FP_INR = 35.0   # False alarm: proactive support check / confirmation friction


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


def build_candidates(pos_weight: float) -> dict[str, Pipeline | ImbPipeline]:
    """Return candidate classifiers with in-fold imputation and rare-class handling."""
    return {
        "logreg_balanced": Pipeline([
            ("fe", OrderFeatureEngineer()),
            ("prep", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
            )),
        ]),
        "logreg_smote": ImbPipeline([
            ("fe", OrderFeatureEngineer()),
            ("prep", build_preprocessor(scale_numeric=True)),
            ("smote", SMOTE(random_state=SEED)),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=SEED,
            )),
        ]),
        "rf_balanced": Pipeline([
            ("fe", OrderFeatureEngineer()),
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            )),
        ]),
        "xgboost_weighted": Pipeline([
            ("fe", OrderFeatureEngineer()),
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=-1,
            )),
        ]),
    }


def evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute classification metrics and business cost at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(fn * COST_FN_INR + fp * COST_FP_INR)
    cost_per_order = total_cost / len(y_true)
    return {
        "threshold": round(float(threshold), 4),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "total_cost_inr": round(total_cost, 2),
        "cost_per_order_inr": round(cost_per_order, 4),
    }


def find_optimal_threshold(y_true: np.ndarray, oof_prob: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Sweep thresholds on OOF training probabilities to minimize business cost."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = [evaluate_at_threshold(y_true, oof_prob, float(t)) for t in grid]
    sweep_df = pd.DataFrame(rows)
    best_idx = int(sweep_df["total_cost_inr"].idxmin())
    best_t = float(sweep_df.loc[best_idx, "threshold"])
    return best_t, sweep_df


def log_experiments(rows: list[dict]) -> None:
    os.makedirs("experiments", exist_ok=True)
    new_df = pd.DataFrame(rows)
    if os.path.exists(LOG_PATH):
        old_df = pd.read_csv(LOG_PATH)
        old_df = old_df[old_df["stage"] != "partB_cancel"]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df.to_csv(LOG_PATH, index=False)


def compute_shap_summary(best_pipe: Pipeline | ImbPipeline, X_test: pd.DataFrame) -> pd.DataFrame:
    """Compute mean |SHAP| values for the positive class on a 500-row test sample."""
    sample_df = X_test.sample(n=min(500, len(X_test)), random_state=SEED)
    fe_out = best_pipe.named_steps["fe"].transform(sample_df)
    X_proc = best_pipe.named_steps["prep"].transform(fe_out)
    feature_names = best_pipe.named_steps["prep"].get_feature_names_out()
    model = best_pipe.named_steps["model"]

    if isinstance(model, (XGBClassifier, RandomForestClassifier)):
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_proc)
        # RandomForest binary classifiers return a list or 3D array (n, f, 2)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]
    else:
        explainer = shap.LinearExplainer(model, X_proc)
        shap_vals = explainer.shap_values(X_proc)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    return (
        pd.DataFrame({
            "feature": [f.replace("num__", "").replace("cat__", "") for f in feature_names],
            "mean_abs_shap_logodds": mean_abs_shap,
        })
        .sort_values("mean_abs_shap_logodds", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].to_numpy(dtype=int)
    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].to_numpy(dtype=int)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    pos_weight = neg_count / max(pos_count, 1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = build_candidates(pos_weight)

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
                "pr_auc": "average_precision",
                "roc_auc": "roc_auc",
                "f1": "f1",
            },
            n_jobs=-1,
        )
        pr_auc = float(scores["test_pr_auc"].mean())
        pr_std = float(scores["test_pr_auc"].std())
        roc_auc = float(scores["test_roc_auc"].mean())
        f1_val = float(scores["test_f1"].mean())

        cv_results.append({
            "model": name,
            "cv_pr_auc": pr_auc,
            "cv_pr_auc_std": pr_std,
            "cv_roc_auc": roc_auc,
            "cv_f1_at_0_5": f1_val,
        })
        exp_rows.append({
            "timestamp_utc": ts_now,
            "stage": "partB_cancel",
            "model": name,
            "cv_primary_metric": round(pr_auc, 4),
            "cv_secondary_metric": round(f1_val, 4),
            "cv_r2_or_auc": round(roc_auc, 4),
            "notes": "5-fold StratifiedKFold on data/train.csv (PR-AUC primary)",
        })

    cv_df = pd.DataFrame(cv_results).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    best_name = str(cv_df.loc[0, "model"])
    best_pipe = candidates[best_name]

    # Out-of-fold probabilities on training set ONLY to choose business-cost threshold
    oof_probs = cross_val_predict(
        best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    best_threshold, _ = find_optimal_threshold(y_train, oof_probs)
    oof_best_metrics = evaluate_at_threshold(y_train, oof_probs, best_threshold)

    # Fit best pipeline on full training set & evaluate on held-out test set
    best_pipe.fit(X_train, y_train)
    test_probs = best_pipe.predict_proba(X_test)[:, 1]

    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))
    test_at_050 = evaluate_at_threshold(y_test, test_probs, 0.50)
    test_at_opt = evaluate_at_threshold(y_test, test_probs, best_threshold)

    # Save model pipeline and threshold metadata
    joblib.dump(best_pipe, MODEL_PATH, compress=3)
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    assert size_mb < 25.0, f"Model file exceeds 25 MB limit: {size_mb:.2f} MB"

    threshold_payload = {
        "selected_model": best_name,
        "threshold": best_threshold,
        "cost_fn_inr": COST_FN_INR,
        "cost_fp_inr": COST_FP_INR,
        "oof_cost_per_order_inr": oof_best_metrics["cost_per_order_inr"],
        "test_cost_per_order_inr": test_at_opt["cost_per_order_inr"],
        "test_pr_auc": round(test_pr_auc, 4),
        "test_roc_auc": round(test_roc_auc, 4),
    }
    with open(THRESH_PATH, "w", encoding="utf-8") as f:
        json.dump(threshold_payload, f, indent=2)

    exp_rows.append({
        "timestamp_utc": ts_now,
        "stage": "partB_cancel",
        "model": f"{best_name}_test",
        "cv_primary_metric": round(test_pr_auc, 4),
        "cv_secondary_metric": round(test_at_opt["f1"], 4),
        "cv_r2_or_auc": round(test_roc_auc, 4),
        "notes": (
            f"Test eval @ t={best_threshold:.2f}; cost/order={test_at_opt['cost_per_order_inr']:.2f} INR; "
            f"saved {MODEL_PATH} ({size_mb:.2f} MB)"
        ),
    })
    log_experiments(exp_rows)

    # SHAP feature importance
    shap_df = compute_shap_summary(best_pipe, X_test)

    # Threshold comparison table on test set
    thresh_compare = pd.DataFrame([
        {"setting": "Default (t = 0.50)", **test_at_050},
        {"setting": f"Cost-optimal (t = {best_threshold:.2f})", **test_at_opt},
    ])

    # Subgroup diagnostics on test set at optimal threshold
    diag = test_df[["payment_mode", "weather"]].copy()
    diag["weather"] = diag["weather"].fillna("missing")
    diag["actual"] = y_test
    diag["pred"] = (test_probs >= best_threshold).astype(int)
    pay_diag = (
        diag.groupby("payment_mode", as_index=False)
        .agg(
            n=("actual", "count"),
            actual_cancel_rate=("actual", "mean"),
            predicted_flag_rate=("pred", "mean"),
        )
        .sort_values("payment_mode")
    )

    # Write Markdown report
    savings_inr = test_at_050["total_cost_inr"] - test_at_opt["total_cost_inr"]
    report = f"""# Part B, Stage 2 — Cancellation-Risk Classifier

## 1. Class Imbalance & Leakage Controls

- **Dataset:** `data/train.csv` (n = {len(train_df)}, positive rate = {y_train.mean():.4%}) and `data/test.csv` (n = {len(test_df)}, positive rate = {y_test.mean():.4%}).
- **Imbalance ratio:** {pos_weight:.2f}:1 (negative:positive). Handled strictly inside 5-fold `StratifiedKFold` via class weights (`balanced` / `scale_pos_weight`) and in-fold `SMOTE` (`imblearn.pipeline.Pipeline`).
- **Leakage exclusion:** `refund_issued` (post-outcome) and `delivery_time_min` (Stage 1 target) are excluded by `OrderFeatureEngineer`.

## 2. 5-Fold Stratified CV Model Comparison

{df_to_md_table(cv_df)}

- **Selected model:** `{best_name}` (highest 5-fold CV PR-AUC = {cv_df.loc[0, 'cv_pr_auc']:.4f}).

## 3. Business-Cost Threshold Selection (OOF Training Only)

- **Cost matrix:** False Negative (missed cancellation) = **INR {COST_FN_INR:.0f}**; False Positive (unnecessary intervention) = **INR {COST_FP_INR:.0f}**.
- **Optimal threshold (`t*`):** `{best_threshold:.2f}` (minimized OOF training cost to **INR {oof_best_metrics['cost_per_order_inr']:.2f}/order**). Saved to `{THRESH_PATH}`.

## 4. Held-Out Test Set Performance (`data/test.csv`)

- **Test PR-AUC:** `{test_pr_auc:.4f}` | **Test ROC-AUC:** `{test_roc_auc:.4f}`
- **Saved artifact:** `{MODEL_PATH}` ({size_mb:.2f} MB)
- **Net test-set cost savings vs. `t = 0.50`:** **INR {savings_inr:.2f}**

{df_to_md_table(thresh_compare)}

## 5. SHAP Feature Importance (Top 10, 500-Row Test Sample)

{df_to_md_table(shap_df)}

## 6. Subgroup Flag Rates by Payment Mode (at `t = {best_threshold:.2f}`)

{df_to_md_table(pay_diag)}
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part B Stage 2 complete | best={best_name} | "
        f"test_pr_auc={test_pr_auc:.4f} | test_roc_auc={test_roc_auc:.4f} | "
        f"t*={best_threshold:.2f} | test_cost/order={test_at_opt['cost_per_order_inr']:.2f} INR"
    )


if __name__ == "__main__":
    main()