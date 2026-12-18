# Model Card — Delivery-Time (ETA) Regression Model

## Model Details
- **Artifact:** `models/eta_pipeline.joblib` (scikit-learn `Pipeline` with `OrderFeatureEngineer`, `ColumnTransformer`, and the best 5-fold CV regressor from Part B Stage 1).
- **Task:** Predict order delivery time in minutes (`delivery_time_min`).
- **Training Data:** `data/train.csv` (9,568 cleaned synthetic orders, stratified split, `seed = 42`).
- **Evaluation Data:** `data/test.csv` (2,392 held-out orders).

## Intended Use
- **Primary use:** Real-time ETA estimation at checkout via `/predict/eta` in `app/main.py`.
- **Out-of-scope use:** Real-world Zomato dispatch or SLA billing (all training data is synthetic).

## Features & Leakage Controls
- **Inputs:** `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`, `city`, `weather`, `payment_mode`, and derived temporal/basket features (`order_hour`, `day_of_week`, `is_weekend`, `is_peak_hour`, `is_late_night`, `value_per_item`).
- **Excluded:** `cancelled`, `refund_issued`, `order_id`, `customer_id`, `restaurant_id`.
- **Imputation:** Median/mode imputation is fitted strictly inside CV folds.

## Performance & Fairness
- See `reports/partB_eta_model.md` for CV/test RMSE, MAE, R², and SHAP attributions.
- See `reports/partE_serving_and_responsible_ai.md` for per-city MAE and mean bias fairness checks.

## Limitations & Monitoring
- Does not model live traffic accidents or restaurant-specific kitchen outages.
- Monitored via `mlops/drift.py` (PSI & KS checks) and `logs/predictions.jsonl`.