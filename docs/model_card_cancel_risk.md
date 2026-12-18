# Model Card — Cancellation-Risk Classifier

## Model Details
- **Artifacts:** `models/cancel_pipeline.joblib` and `models/cancel_threshold.json` (plus `models/cancel_mlp.pt` as benchmarked PyTorch challenger).
- **Task:** Binary classification of order cancellation risk (`cancelled`, ~6.53% positive rate).
- **Decision Threshold:** Chosen strictly on out-of-fold training probabilities to minimize expected business cost (`FN = INR 250`, `FP = INR 35`).

## Intended Use
- **Primary use:** Flagging high-risk orders at placement via `/predict/cancel` for lightweight proactive confirmation (e.g., COD verification or rider prioritization).
- **Out-of-scope use:** Automated order rejection or customer banning without human review.

## Leakage & Imbalance Controls
- **Excluded:** Post-outcome `refund_issued` and Stage 1 target `delivery_time_min`.
- **Imbalance:** Handled inside 5-fold `StratifiedKFold` via class weighting and in-fold `SMOTE`.

## Performance & Fairness
- See `reports/partB_cancel_risk.md` and `reports/partB_neural_challenger.md` for PR-AUC, ROC-AUC, cost savings vs. `t = 0.50`, and SHAP attributions.
- See `reports/partE_serving_and_responsible_ai.md` for demographic parity and equal opportunity differences across cities.

## Limitations
- High-risk flags are correlated with `payment_mode = cod` and `weather = heavy_rain`; interventions must remain supportive rather than punitive to avoid penalizing cash-only customers.