"""Part B, Stage 3: PyTorch MLP Challenger for Cancellation Risk."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.features import OrderFeatureEngineer, build_preprocessor

SEED = 42
TARGET = "cancelled"
MODEL_PATH = "models/cancel_mlp.pt"
STAGE2_THRESH_PATH = "models/cancel_threshold.json"
LOG_PATH = "experiments/experiment_log.csv"
REPORT_PATH = "reports/partB_neural_challenger.md"

COST_FN_INR = 250.0
COST_FP_INR = 35.0


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class CancelMLP(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(fn * COST_FN_INR + fp * COST_FP_INR)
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
        "cost_per_order_inr": round(total_cost / len(y_true), 4),
    }


def find_optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best_t, best_cost = 0.50, float("inf")
    for t in grid:
        cost = evaluate_at_threshold(y_true, probs, float(t))["total_cost_inr"]
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t


def log_experiment(row: dict) -> None:
    os.makedirs("experiments", exist_ok=True)
    new_df = pd.DataFrame([row])
    if os.path.exists(LOG_PATH):
        old_df = pd.read_csv(LOG_PATH)
        old_df = old_df[old_df["stage"] != "partB_neural"]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df.to_csv(LOG_PATH, index=False)


def main() -> None:
    set_seed(SEED)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")

    X_train_full = train_df.drop(columns=[TARGET])
    y_train_full = train_df[TARGET].to_numpy(dtype=np.float32)
    X_test_raw = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].to_numpy(dtype=int)

    # Stratified train/val split from training set only (for early stopping + threshold tuning)
    X_tr_df, X_val_df, y_tr, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.15,
        random_state=SEED,
        stratify=y_train_full.astype(int),
    )

    fe = OrderFeatureEngineer()
    prep = build_preprocessor(scale_numeric=True)

    X_tr = prep.fit_transform(fe.transform(X_tr_df)).astype(np.float32)
    X_val = prep.transform(fe.transform(X_val_df)).astype(np.float32)
    X_test = prep.transform(fe.transform(X_test_raw)).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=256,
        shuffle=True,
    )

    pos_count = float((y_tr == 1).sum())
    neg_count = float((y_tr == 0).sum())
    pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], dtype=torch.float32)

    model = CancelMLP(in_features=X_tr.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_pr = -1.0
    best_state = None
    patience, wait = 8, 0
    epochs_run = 0

    X_val_t = torch.from_numpy(X_val)
    for epoch in range(1, 51):
        epochs_run = epoch
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).numpy()
        val_pr = float(average_precision_score(y_val.astype(int), val_probs))

        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_val_t)).numpy()
        test_probs = torch.sigmoid(model(torch.from_numpy(X_test))).numpy()

    mlp_thresh = find_optimal_threshold(y_val.astype(int), val_probs)
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))
    mlp_test_metrics = evaluate_at_threshold(y_test, test_probs, mlp_thresh)

    # Save PyTorch checkpoint (< 25 MB)
    torch.save(
        {
            "state_dict": best_state,
            "in_features": X_tr.shape[1],
            "threshold": mlp_thresh,
            "seed": SEED,
        },
        MODEL_PATH,
    )
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    assert size_mb < 25.0, f"MLP model exceeds 25 MB limit: {size_mb:.2f} MB"

    # Load Stage 2 champion metrics for direct comparison
    s2 = {}
    if os.path.exists(STAGE2_THRESH_PATH):
        with open(STAGE2_THRESH_PATH, "r", encoding="utf-8") as f:
            s2 = json.load(f)

    ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    log_experiment({
        "timestamp_utc": ts_now,
        "stage": "partB_neural",
        "model": "pytorch_mlp_challenger",
        "cv_primary_metric": round(test_pr_auc, 4),
        "cv_secondary_metric": round(mlp_test_metrics["f1"], 4),
        "cv_r2_or_auc": round(test_roc_auc, 4),
        "notes": (
            f"Val PR-AUC={best_val_pr:.4f}; test @ t={mlp_thresh:.2f}, "
            f"cost/order={mlp_test_metrics['cost_per_order_inr']:.2f} INR ({size_mb:.2f} MB)"
        ),
    })

    s2_name = s2.get("selected_model", "Stage 2 Champion")
    s2_pr = s2.get("test_pr_auc", "N/A")
    s2_roc = s2.get("test_roc_auc", "N/A")
    s2_cost = s2.get("test_cost_per_order_inr", "N/A")
    s2_t = s2.get("threshold", "N/A")

    winner = (
        "PyTorch MLP Challenger"
        if isinstance(s2_cost, (int, float)) and mlp_test_metrics["cost_per_order_inr"] < s2_cost
        else f"Stage 2 Champion (`{s2_name}`)"
    )

    report = f"""# Part B, Stage 3 — PyTorch Neural-Network Challenger

## 1. Architecture & Training Setup

- **Architecture:** `Input ({X_tr.shape[1]}) -> Linear(64) -> BatchNorm -> ReLU -> Dropout(0.3) -> Linear(32) -> BatchNorm -> ReLU -> Dropout(0.2) -> Linear(1)`
- **Loss & Imbalance Handling:** `BCEWithLogitsLoss(pos_weight={float(pos_weight.item()):.2f})` on CPU (`seed = {SEED}`).
- **Optimizer & Early Stopping:** `AdamW(lr=1e-3, weight_decay=1e-4)`, stopped at epoch `{epochs_run}` (best validation PR-AUC = `{best_val_pr:.4f}`).
- **Saved artifact:** `{MODEL_PATH}` ({size_mb:.2f} MB).

## 2. Head-to-Head Comparison on Held-Out Test Orders (`data/test.csv`)

| Model | Threshold (`t*`) | Test PR-AUC | Test ROC-AUC | Test Cost / Order (INR) |
|---|---|---|---|---|
| Stage 2 Champion (`{s2_name}`) | {s2_t} | {s2_pr} | {s2_roc} | {s2_cost} |
| PyTorch MLP Challenger | {mlp_thresh:.2f} | {test_pr_auc:.4f} | {test_roc_auc:.4f} | {mlp_test_metrics['cost_per_order_inr']:.4f} |

## 3. MLP Test-Set Breakdown (at `t = {mlp_thresh:.2f}`)

- **Precision:** `{mlp_test_metrics['precision']:.4f}` | **Recall:** `{mlp_test_metrics['recall']:.4f}` | **F1:** `{mlp_test_metrics['f1']:.4f}`
- **Confusion Matrix:** TP = `{mlp_test_metrics['tp']}`, FP = `{mlp_test_metrics['fp']}`, FN = `{mlp_test_metrics['fn']}`, TN = `{mlp_test_metrics['tn']}`
- **Total Test Cost:** `INR {mlp_test_metrics['total_cost_inr']:.2f}`

## 4. Deployment Decision

- **Recommended production model:** **{winner}**. Tabular tree/linear models remain easier to explain with Tree/Linear SHAP and cheaper to serve on CPU, so the MLP is retained as a benchmarked challenger unless it meaningfully lowers business cost.
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part B Stage 3 complete | val_pr_auc={best_val_pr:.4f} | "
        f"test_pr_auc={test_pr_auc:.4f} | test_roc_auc={test_roc_auc:.4f} | "
        f"t*={mlp_thresh:.2f} | test_cost/order={mlp_test_metrics['cost_per_order_inr']:.2f} INR"
    )


if __name__ == "__main__":
    main()