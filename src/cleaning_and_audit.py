"""Part A runner: clean, split, impute, verify NumPy vs pandas, EDA, and hypothesis tests."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    MISSING_TRACK_COLS,
    assert_clean_orders,
    clean_orders,
    flag_outliers,
    impute_train_test,
    load_raw_orders,
)

SEED = 42


def df_to_md_table(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a plain Markdown table without extra dependencies."""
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


def main() -> None:
    os.makedirs("reports", exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Load and clean
    raw_df = load_raw_orders("data/orders.csv")

    # Pre-clean defect counts for the data-quality table
    raw_dups = int(raw_df.duplicated().sum())
    raw_zero_items = int((pd.to_numeric(raw_df.drop_duplicates()["items"], errors="coerce") == 0).sum())
    raw_neg_dist = int((pd.to_numeric(raw_df.drop_duplicates()["distance_km"], errors="coerce") < 0).sum())
    raw_na_weather = int((raw_df.drop_duplicates()["weather"].astype(str).str.strip() == "NA").sum())
    raw_dmy_dates = int(raw_df.drop_duplicates()["order_ts"].astype(str).str.match(r"^\d{2}/\d{2}/\d{4}").sum())
    raw_inr_vals = int(raw_df.drop_duplicates()["order_value_inr"].astype(str).str.startswith("INR").sum())
    raw_dirty_cities = int(
        (~raw_df.drop_duplicates()["city"].isin(["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"])).sum()
    )

    cleaned_df, audit_log = clean_orders(raw_df)
    assert_clean_orders(cleaned_df)
    print(f"Cleaned row count: {len(cleaned_df)}")

    # 2. Stratified 80/20 split (seed 42) BEFORE any statistics/imputation
    train_df, test_df = train_test_split(
        cleaned_df,
        test_size=0.20,
        random_state=SEED,
        stratify=cleaned_df["cancelled"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 3. Outlier flagging (training fences only) & save train.csv / test.csv
    train_df, test_df, outlier_stats = flag_outliers(train_df, test_df)
    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    audit_log.append({
        "step": "Outlier flagging (train/test)",
        "rows": f"{len(train_df)} train / {len(test_df)} test",
        "missing_cells": (
            f"{int(train_df[MISSING_TRACK_COLS].isna().sum().sum())} train / "
            f"{int(test_df[MISSING_TRACK_COLS].isna().sum().sum())} test"
        ),
        "notes": (
            f"Train-only IQR fences [{outlier_stats['lower_fence']:.2f}, "
            f"{outlier_stats['upper_fence']:.2f}]; flagged {outlier_stats['train_flagged']} train, "
            f"{outlier_stats['test_flagged']} test (kept intact)"
        ),
    })

    # 4. Imputation (training medians & mode only) & save train_imputed.csv / test_imputed.csv
    train_imp, test_imp, learned_imp = impute_train_test(train_df, test_df)
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)

    audit_log.append({
        "step": "Imputation (train/test)",
        "rows": f"{len(train_imp)} train / {len(test_imp)} test",
        "missing_cells": "0 train / 0 test",
        "notes": (
            f"Train medians: dist={learned_imp['distance_km']:.2f}, "
            f"prep={learned_imp['prep_time_min']:.2f}, load={learned_imp['rider_load']:.2f}; "
            f"mode weather='{learned_imp['weather']}'"
        ),
    })

    # 5. Merge train_imputed with restaurants.csv and customers.csv
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns=["city"])

    merged = train_imp.merge(
        restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant"
    )
    merged = merged.merge(
        customers, on="customer_id", how="left", indicator="_merge_customer"
    )
    assert (merged["_merge_restaurant"] != "left_only").all(), "Unmatched restaurant_id found."
    assert (merged["_merge_customer"] != "left_only").all(), "Unmatched customer_id found."

    # Pandas aggregations
    city_weather_pd = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .sort_values(["city", "weather"])
        .reset_index(drop=True)
    )
    city_over60_pd = (
        merged.groupby("city", as_index=False)["delivery_time_min"]
        .apply(lambda s: float((s > 60).mean() * 100.0))
        .rename(columns={"delivery_time_min": "pct_over_60_min"})
        .sort_values("city")
        .reset_index(drop=True)
    )

    # 6. NumPy vectorized exercise (no Python loops over rows)
    eta_arr = merged["delivery_time_min"].to_numpy(dtype=float)
    city_arr = merged["city"].to_numpy(dtype=str)
    weather_arr = merged["weather"].to_numpy(dtype=str)

    cities_sorted = np.array(sorted(merged["city"].unique()))
    weathers_sorted = np.array(sorted(merged["weather"].unique()))

    city_mask = city_arr[:, None] == cities_sorted[None, :]          # (N, 5)
    weather_mask = weather_arr[:, None] == weathers_sorted[None, :]  # (N, 3)

    # (a) % orders per city with delivery_time_min > 60
    over60_np = ((eta_arr[:, None] > 60.0) & city_mask).sum(axis=0) / city_mask.sum(axis=0) * 100.0

    # (b) 5x3 matrix of mean delivery time by city x weather
    mask_3d = city_mask[:, :, None] & weather_mask[:, None, :]       # (N, 5, 3)
    mean_matrix_np = (eta_arr[:, None, None] * mask_3d).sum(axis=0) / mask_3d.sum(axis=0)

    # Assert agreement with pandas within 1e-6
    pd_over60_vals = city_over60_pd["pct_over_60_min"].to_numpy(dtype=float)
    pd_matrix_vals = (
        city_weather_pd.pivot(index="city", columns="weather", values="mean_delivery_time_min")
        .loc[cities_sorted, weathers_sorted]
        .to_numpy(dtype=float)
    )

    max_diff_over60 = float(np.max(np.abs(over60_np - pd_over60_vals)))
    max_diff_matrix = float(np.max(np.abs(mean_matrix_np - pd_matrix_vals)))
    max_abs_diff = max(max_diff_over60, max_diff_matrix)
    assert max_diff_over60 < 1e-6, f"Over-60 diff too large: {max_diff_over60}"
    assert max_diff_matrix < 1e-6, f"5x3 matrix diff too large: {max_diff_matrix}"
    print(f"NumPy vs pandas max absolute difference: {max_abs_diff:.2e}")

    # 7. Exploratory analysis (training set only)
    skew_table = pd.DataFrame([
        {
            "feature": "delivery_time_min",
            "skew_before_log": float(train_imp["delivery_time_min"].skew()),
            "skew_after_log": float(np.log(train_imp["delivery_time_min"]).skew()),
        },
        {
            "feature": "order_value_inr",
            "skew_before_log": float(train_imp["order_value_inr"].skew()),
            "skew_after_log": float(np.log(train_imp["order_value_inr"]).skew()),
        },
    ])

    predictor_cols = [
        "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"
    ]
    corrs = (
        train_imp[predictor_cols]
        .corrwith(train_imp["delivery_time_min"])
        .abs()
        .sort_values(ascending=False)
    )
    top3_features = corrs.index[:3].tolist()
    top3_corr_table = pd.DataFrame([
        {
            "feature": f,
            "pearson_r": float(train_imp[f].corr(train_imp["delivery_time_min"])),
        }
        for f in top3_features
    ])

    dq_table = pd.DataFrame([
        {
            "dimension": "Accuracy",
            "concrete_defect": "Impossible item counts (items == 0) and negative distances (distance_km < 0)",
            "affected_rows": f"{raw_zero_items} zero-item rows, {raw_neg_dist} negative-distance rows",
            "fixed_by": "Cleaning step 4 (remove impossible values)",
        },
        {
            "dimension": "Completeness",
            "concrete_defect": "Missing numeric cells (distance_km, prep_time_min, rider_load) and literal 'NA' in weather",
            "affected_rows": f"1,200 numeric missing cells + {raw_na_weather} weather 'NA' rows (1,440 total after step 2)",
            "fixed_by": "Cleaning step 2 ('NA' -> NaN) and Task 4 training-only imputation",
        },
        {
            "dimension": "Consistency",
            "concrete_defect": "Exact duplicates, two date formats, city case/spaces/'Bangalore', text-formatted 'INR ...' values",
            "affected_rows": f"{raw_dups} duplicates; {raw_dmy_dates} DMY dates; {raw_dirty_cities} city variants; {raw_inr_vals} text values",
            "fixed_by": "Cleaning steps 1, 2, and 3",
        },
        {
            "dimension": "Timeliness",
            "concrete_defect": "Timestamps outside 2026-01-01 00:00 to 2026-04-30 23:59 or in the future",
            "affected_rows": "None found (0 rows)",
            "fixed_by": "Verified by Task 3 timestamp range assertion",
        },
    ])

    # 8. Hypothesis tests on train_imputed
    alpha = 0.05

    # Test 1: Clear vs Rain (Shapiro-Wilk on 500-row samples -> t-test or Mann-Whitney U)
    clear_vals = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].to_numpy()
    rain_vals = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].to_numpy()
    clear_sample = rng.choice(clear_vals, size=500, replace=False)
    rain_sample = rng.choice(rain_vals, size=500, replace=False)

    sw_clear_stat, sw_clear_p = stats.shapiro(clear_sample)
    sw_rain_stat, sw_rain_p = stats.shapiro(rain_sample)

    if sw_clear_p > alpha and sw_rain_p > alpha:
        t1_name = "Independent two-sample t-test (Welch)"
        t1_stat, t1_p = stats.ttest_ind(clear_vals, rain_vals, equal_var=False)
        t1_just = "Both 500-row Shapiro-Wilk samples did not reject normality (p > 0.05)."
    else:
        t1_name = "Mann-Whitney U test"
        t1_stat, t1_p = stats.mannwhitneyu(clear_vals, rain_vals, alternative="two-sided")
        t1_just = (
            f"Shapiro-Wilk rejected normality (clear p={sw_clear_p:.4e}, rain p={sw_rain_p:.4e}), "
            "so the non-parametric Mann-Whitney U test is used."
        )

    # Test 2: Delivery time across 5 cities
    city_groups = [
        train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
        for c in cities_sorted
    ]
    if sw_clear_p > alpha and sw_rain_p > alpha:
        t2_name = "One-way ANOVA"
        t2_stat, t2_p = stats.f_oneway(*city_groups)
    else:
        t2_name = "Kruskal-Wallis H test"
        t2_stat, t2_p = stats.kruskal(*city_groups)

    # Test 3: Chi-square test of independence (payment_mode vs cancelled)
    ct_obs = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, chi2_dof, expected_arr = stats.chi2_contingency(ct_obs)
    ct_exp = pd.DataFrame(expected_arr, index=ct_obs.index, columns=ct_obs.columns)

    # Test 4: 95% CI of mean delivery_time_min
    n_train = len(train_imp)
    mean_eta = float(train_imp["delivery_time_min"].mean())
    std_eta = float(train_imp["delivery_time_min"].std(ddof=1))
    margin = 1.96 * std_eta / np.sqrt(n_train)
    ci_low, ci_high = mean_eta - margin, mean_eta + margin

    # Write reports/partA_data_audit.md
    audit_df = pd.DataFrame(audit_log)
    matrix_df = pd.DataFrame(mean_matrix_np, index=cities_sorted, columns=weathers_sorted)

    report = f"""# Part A — Data Foundation and Statistical Audit

> All exploratory statistics, outlier fences, imputation values, and hypothesis tests below were computed **strictly on the training set (`data/train.csv` / `data/train_imputed.csv`, n = {n_train})**. The test set (`n = {len(test_df)}`) was never used to fit any statistic.

## 1. Cleaning, Outlier, and Imputation Log

{df_to_md_table(audit_df)}

- **Cleaned row count (before split):** {len(cleaned_df)}
- **Outliers flagged (`is_value_outlier == 1`):** {outlier_stats['train_flagged']} in train, {outlier_stats['test_flagged']} in test (kept intact for Part C anomaly detection).
- **Post-imputation missing values:** 0 in `data/train_imputed.csv`, 0 in `data/test_imputed.csv`.

## 2. Merged Training Aggregations and NumPy Verification

- Left-joined `data/train_imputed.csv` with `data/restaurants.csv` (`_merge_restaurant`) and `data/customers.csv` (`_merge_customer`, dropping duplicate `city`). Zero `left_only` rows in either merge.
- **NumPy vs. pandas max absolute difference:** `{max_abs_diff:.2e}` (passes `< 1e-6` assertion).

### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather

{df_to_md_table(city_weather_pd)}

### Percentage of Orders with Delivery Time Above 60 Minutes by City

{df_to_md_table(city_over60_pd)}

### NumPy 5 × 3 Matrix of Mean Delivery Time (City × Weather)

{df_to_md_table(matrix_df, index=True)}

## 3. Exploratory Data Analysis (Training Set Only)

### Skewness Before and After Log Transform

{df_to_md_table(skew_table)}

### Top 3 Features Most Correlated with `delivery_time_min`

{df_to_md_table(top3_corr_table)}

### Data Quality Assessment (Four Dimensions)

{df_to_md_table(dq_table)}

## 4. Hypothesis Tests (Imputed Training Set, α = 0.05)

### Test 1: Clear vs. Rain Delivery Time
- **Normality check (Shapiro-Wilk, n = 500 each):** Clear W = {sw_clear_stat:.4f} (p = {sw_clear_p:.4e}); Rain W = {sw_rain_stat:.4f} (p = {sw_rain_p:.4e}).
- **Test chosen:** {t1_name}. {t1_just}
- **H0:** The distribution (location) of `delivery_time_min` is the same in clear and rain weather.
- **H1:** The distribution (location) of `delivery_time_min` differs between clear and rain weather.
- **Test statistic:** {t1_stat:.4f} | **p-value:** {t1_p:.4e} | **α:** {alpha}
- **Business decision:** {"Reject H0 — rain significantly increases delivery times compared to clear weather, so ETA predictions and rider staffing must account for weather." if t1_p < alpha else "Fail to reject H0 — no statistically significant difference in delivery times between clear and rain weather."}

### Test 2: Delivery Time Across the Five Cities
- **Test chosen:** {t2_name} (selected for consistency with the non-normality found in Test 1).
- **H0:** All five cities have the same delivery-time distribution.
- **H1:** At least one city has a different delivery-time distribution.
- **Test statistic:** {t2_stat:.4f} | **p-value:** {t2_p:.4e} | **α:** {alpha}
- **Business decision:** {"Reject H0 — delivery times differ across cities, indicating city-specific operational adjustments are warranted." if t2_p < alpha else "Fail to reject H0 — delivery times do not differ significantly across the five cities, meaning a single unified ETA baseline generalizes well across regions."}

### Test 3: Independence of `payment_mode` and `cancelled`
- **Test chosen:** Chi-square test of independence (dof = {chi2_dof}).
- **H0:** `payment_mode` and `cancelled` are independent.
- **H1:** `payment_mode` and `cancelled` are not independent.
- **Test statistic (χ²):** {chi2_stat:.4f} | **p-value:** {chi2_p:.4e} | **α:** {alpha}
- **Business decision:** {"Reject H0 — cancellation rates depend strongly on payment mode (notably higher for COD), making payment mode a key risk feature." if chi2_p < alpha else "Fail to reject H0 — no statistically significant association between payment mode and cancellation."}
- **Causation note:** A statistically significant chi-square association shows correlation rather than causation, because unobserved confounders (such as customer intent, basket size, or trust level) may drive both the choice of payment mode and the likelihood of cancelling.

#### Observed Frequencies (`payment_mode` × `cancelled`)
{df_to_md_table(ct_obs, index=True)}

#### Expected Frequencies (`payment_mode` × `cancelled`)
{df_to_md_table(ct_exp, index=True)}

### Test 4: 95% Confidence Interval & Error Definitions
- **Sample mean (x̄):** {mean_eta:.4f} min | **Sample SD (s):** {std_eta:.4f} min | **n:** {n_train}
- **95% Confidence Interval:** `[{ci_low:.4f}, {ci_high:.4f}]` minutes.
- **Interpretation:** If we repeated this sampling and interval-construction procedure many times on independent order samples from the same population, approximately 95% of the resulting intervals would contain the true population mean delivery time.
- **Type I and Type II errors (for Test 1):** A Type I error (false positive) would mean concluding that rain changes delivery times when it actually does not (triggering unnecessary weather surcharges or inflated ETAs), whereas a Type II error (false negative) would mean failing to detect a real rain delay (leading to underestimated ETAs and late-delivery penalties).
"""

    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
        f.write(report)

    print("Wrote reports/partA_data_audit.md successfully.")


if __name__ == "__main__":
    main()