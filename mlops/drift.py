"""Part E: Feature drift detection using PSI and Kolmogorov-Smirnov (KS) test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between baseline (expected) and current (actual)."""
    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(np.quantile(expected, quantiles))
    if len(breakpoints) < 3:
        return 0.0
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)

    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-6, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def check_feature_drift(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str],
) -> pd.DataFrame:
    """Return a drift summary table with PSI, KS statistic, p-value, and status."""
    rows = []
    for col in numeric_cols:
        base_vals = baseline_df[col].dropna().to_numpy(dtype=float)
        curr_vals = current_df[col].dropna().to_numpy(dtype=float)
        psi = compute_psi(base_vals, curr_vals)
        ks_stat, ks_p = ks_2samp(base_vals, curr_vals)

        if psi >= 0.25:
            status = "SIGNIFICANT_DRIFT"
        elif psi >= 0.10:
            status = "MODERATE_DRIFT"
        else:
            status = "STABLE"

        rows.append({
            "feature": col,
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_p_value": f"{ks_p:.4e}",
            "status": status,
        })
    return pd.DataFrame(rows)