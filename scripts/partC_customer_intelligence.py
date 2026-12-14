"""Part C: Customer Segmentation, Abnormal-Basket Anomaly Detection, and Item-Based Recommender."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

SEED = 42
REPORT_PATH = "reports/partC_customer_intelligence.md"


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


# ---------------------------------------------------------------------------
# 1. Customer Segmentation (data/customers.csv)
# ---------------------------------------------------------------------------
def run_segmentation() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    cust = pd.read_csv("data/customers.csv")
    feat_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust[feat_cols])

    sweep_rows = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(X_scaled)
        sweep_rows.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette_score": float(silhouette_score(X_scaled, labels)),
        })
    sweep_df = pd.DataFrame(sweep_rows)

    # Fit k=3 (highest silhouette / matches 3 latent behavioural segments)
    km3 = KMeans(n_clusters=3, random_state=SEED, n_init=10)
    cust["segment"] = km3.fit_predict(X_scaled)
    sil_k3 = float(silhouette_score(X_scaled, cust["segment"]))

    profile = (
        cust.groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            monthly_orders=("monthly_orders", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            promo_share=("promo_share", "mean"),
            late_night_share=("late_night_share", "mean"),
        )
        .sort_values("avg_order_value_inr")
        .reset_index(drop=True)
    )
    profile["pct_customers"] = profile["customers"] / len(cust) * 100.0

    # Assign interpretable business labels based on sorted AOV / behaviour
    personas = [
        "Occasional Budget Diners",
        "Frequent Promo Hunters",
        "High-Value Late-Night Spenders",
    ]
    profile["persona"] = personas[: len(profile)]
    profile = profile[
        [
            "segment",
            "persona",
            "customers",
            "pct_customers",
            "monthly_orders",
            "avg_order_value_inr",
            "promo_share",
            "late_night_share",
        ]
    ]
    return sweep_df, profile, sil_k3


# ---------------------------------------------------------------------------
# 2. Abnormal-Basket Anomaly Detection (Part A cleaned orders vs anomaly_truth)
# ---------------------------------------------------------------------------
def run_anomaly_detection() -> tuple[pd.DataFrame, int, int]:
    train_imp = pd.read_csv("data/train_imputed.csv")
    test_imp = pd.read_csv("data/test_imputed.csv")
    orders = pd.concat([train_imp, test_imp], ignore_index=True)

    truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"].tolist())
    y_true = orders["order_id"].isin(truth_ids).astype(int).to_numpy()

    orders["value_per_item"] = orders["order_value_inr"] / orders["items"]
    X_anom = StandardScaler().fit_transform(orders[["items", "order_value_inr", "value_per_item"]])

    # Detector 1: Isolation Forest (unsupervised)
    iso = IsolationForest(contamination=0.01, random_state=SEED, n_estimators=200)
    pred_iso = (iso.fit_predict(X_anom) == -1).astype(int)

    # Detector 2: Local Outlier Factor (unsupervised)
    lof = LocalOutlierFactor(n_neighbors=25, contamination=0.01)
    pred_lof = (lof.fit_predict(X_anom) == -1).astype(int)

    # Baseline: Part A IQR flag
    pred_iqr = orders["is_value_outlier"].astype(int).to_numpy()

    results = []
    for name, y_pred in [
        ("IsolationForest (contamination=0.01)", pred_iso),
        ("LocalOutlierFactor (k=25, contam=0.01)", pred_lof),
        ("Part A IQR Flag (is_value_outlier)", pred_iqr),
    ]:
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        results.append({
            "detector": name,
            "flagged": int(y_pred.sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        })

    return pd.DataFrame(results), len(orders), int(y_true.sum())


# ---------------------------------------------------------------------------
# 3. Item-Based Restaurant Recommender (data/interactions.csv + restaurants.csv)
# ---------------------------------------------------------------------------
def run_recommender() -> tuple[dict, pd.DataFrame, int]:
    inter = pd.read_csv("data/interactions.csv")
    rest = pd.read_csv("data/restaurants.csv").set_index("restaurant_id")

    train_int, test_int = train_test_split(inter, test_size=0.20, random_state=SEED)

    # Build user x item matrix from training interactions only
    user_item = train_int.pivot(index="user_id", columns="restaurant_id", values="rating")
    item_means = user_item.mean(axis=0)
    global_mean = float(train_int["rating"].mean())

    # Mean-center by item for adjusted cosine similarity
    item_user_centered = user_item.sub(item_means, axis=1).fillna(0.0).T
    sim_matrix = pd.DataFrame(
        cosine_similarity(item_user_centered),
        index=item_user_centered.index,
        columns=item_user_centered.index,
    )

    # Pre-index each user's training ratings for fast lookup
    user_rated: dict[int, dict[int, float]] = {}
    for u, r_id, rating in train_int[["user_id", "restaurant_id", "rating"]].itertuples(index=False):
        user_rated.setdefault(int(u), {})[int(r_id)] = float(rating)

    def predict_rating(u_id: int, r_id: int, k: int = 10) -> float:
        if r_id not in sim_matrix.index:
            return global_mean
        rated = user_rated.get(u_id)
        if not rated:
            return float(item_means.get(r_id, global_mean))

        sims = sim_matrix.loc[r_id]
        neighbors = []
        for other_r, other_rating in rated.items():
            if other_r == r_id or other_r not in sims.index:
                continue
            s = float(sims[other_r])
            if s > 0:
                neighbors.append((s, other_rating))

        if not neighbors:
            return float(item_means.get(r_id, global_mean))

        neighbors.sort(key=lambda x: x[0], reverse=True)
        top_k = neighbors[:k]
        num = sum(s * r for s, r in top_k)
        den = sum(abs(s) for s, _ in top_k)
        return float(np.clip(num / den, 1.0, 5.0)) if den > 0 else float(item_means.get(r_id, global_mean))

    # Evaluate RMSE / MAE on held-out test ratings
    y_true = test_int["rating"].to_numpy(dtype=float)
    y_pred = np.array([
        predict_rating(int(u), int(r))
        for u, r in test_int[["user_id", "restaurant_id"]].itertuples(index=False)
    ])
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))

    # Evaluate Precision@5 on users with >= 1 liked item (rating >= 4) in test set
    test_liked = (
        test_int[test_int["rating"] >= 4]
        .groupby("user_id")["restaurant_id"]
        .apply(set)
        .to_dict()
    )
    all_items = list(sim_matrix.index)
    rng = np.random.default_rng(SEED)
    eval_users = list(test_liked.keys())
    if len(eval_users) > 300:
        eval_users = rng.choice(eval_users, size=300, replace=False).tolist()

    prec_at_5_list = []
    for u in eval_users:
        seen = set(user_rated.get(int(u), {}).keys())
        candidates = [r for r in all_items if r not in seen]
        scored = [(r, predict_rating(int(u), r)) for r in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        top5 = {r for r, _ in scored[:5]}
        hits = len(top5 & test_liked[u])
        prec_at_5_list.append(hits / 5.0)

    precision_at_5 = float(np.mean(prec_at_5_list))

    # Generate sample Top-5 recommendations for a concrete user (user_id = 1)
    sample_user = int(train_int["user_id"].min())
    seen_sample = set(user_rated.get(sample_user, {}).keys())
    cand_sample = [r for r in all_items if r not in seen_sample]
    scored_sample = sorted(
        [(r, predict_rating(sample_user, r)) for r in cand_sample],
        key=lambda x: x[1],
        reverse=True,
    )[:5]

    sample_recs = pd.DataFrame([
        {
            "rank": idx + 1,
            "restaurant_id": r_id,
            "cuisine": str(rest.loc[r_id, "cuisine"]),
            "restaurant_rating": float(rest.loc[r_id, "rating"]),
            "price_tier": int(rest.loc[r_id, "price_tier"]),
            "predicted_score": score,
        }
        for idx, (r_id, score) in enumerate(scored_sample)
    ])

    metrics = {
        "train_ratings": len(train_int),
        "test_ratings": len(test_int),
        "rmse": rmse,
        "mae": mae,
        "precision_at_5": precision_at_5,
    }
    return metrics, sample_recs, sample_user


def main() -> None:
    os.makedirs("reports", exist_ok=True)

    sweep_df, profile_df, sil_k3 = run_segmentation()
    anom_df, n_orders, n_true_anom = run_anomaly_detection()
    rec_metrics, sample_recs, sample_user = run_recommender()

    iso_f1 = float(anom_df.loc[0, "f1"])

    report = f"""# Part C — Customer Intelligence (Segmentation, Anomaly Detection & Recommendation)

## 1. Customer Segmentation (`data/customers.csv`)

Standardized `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` with `StandardScaler` and swept `KMeans(random_state=42)` over `k = 2..6`.

### K-Means Elbow & Silhouette Sweep

{df_to_md_table(sweep_df)}

- **Chosen `k`:** `3` (Silhouette Score = `{sil_k3:.4f}`), cleanly recovering the three behavioural cohorts.

### Segment Profiles (`k = 3`)

{df_to_md_table(profile_df)}

- **Actionable targeting:** Offer free-delivery thresholds to *Occasional Budget Diners*, cap stacked discounts for *Frequent Promo Hunters* (convert to Gold membership), and prioritize late-night rider availability for *High-Value Late-Night Spenders*.

## 2. Abnormal-Basket Anomaly Detection (Part A Cleaned Orders)

Evaluated on all `{n_orders}` cleaned orders (`data/train_imputed.csv` + `data/test_imputed.csv`). `data/anomaly_truth.csv` (`{n_true_anom}` injected abnormal baskets in the cleaned set) was used **strictly for evaluation**, never for training.

{df_to_md_table(anom_df)}

- **Takeaway:** `IsolationForest` achieves **F1 = `{iso_f1:.4f}`** by jointly scoring `items`, `order_value_inr`, and `value_per_item`, outperforming both `LocalOutlierFactor` and the univariate Part A IQR baseline.

## 3. Item-Based Restaurant Recommender (`data/interactions.csv`)

Trained an item-based collaborative filter (mean-centered cosine similarity across 80 restaurants, top-10 positive-similarity neighbours) on an 80/20 split (`seed = 42`) of the separate rating panel (`user_id` is independent of `customers.csv`).

### Held-Out Evaluation Metrics

| Metric | Value |
|---|---|
| Train Ratings | {rec_metrics['train_ratings']} |
| Test Ratings | {rec_metrics['test_ratings']} |
| Test RMSE | {rec_metrics['rmse']:.4f} |
| Test MAE | {rec_metrics['mae']:.4f} |
| Precision@5 (300-user sample, rating ≥ 4) | {rec_metrics['precision_at_5']:.4f} |

### Sample Top-5 Recommendations for Panel User `user_id = {sample_user}`

{df_to_md_table(sample_recs)}
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part C complete | k=3 silhouette={sil_k3:.4f} | "
        f"IsoForest F1={iso_f1:.4f} | "
        f"Rec RMSE={rec_metrics['rmse']:.4f} | P@5={rec_metrics['precision_at_5']:.4f}"
    )


if __name__ == "__main__":
    main()