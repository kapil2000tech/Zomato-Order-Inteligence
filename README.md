# Zomato Order Intelligence

End-to-end machine learning, retrieval-augmented support, and MLOps system for a fictional food-delivery platform. All data is synthetic and deterministically generated (`seed = 2026`) by `data/generate_data.py`; no real Zomato data, policy, or system is involved.

## System Overview

 **Part A — Data Foundation & Statistical Audit:** Cleans deliberate data defects in `orders.csv`, enforces strict post-cleaning assertions, creates a stratified 80/20 split (`seed = 42`), flags training-only IQR outliers, imputes missing values, verifies NumPy vs. pandas parity within `1e-6`, and runs exploratory and hypothesis tests.
 **Part B — Predictive Modelling:** Delivery-time (ETA) regression (Stage 1), cost-sensitive cancellation-risk classification (Stage 2), and a PyTorch CPU neural-network challenger (Stage 3), all evaluated on the exact same Part A split with in-fold preprocessing and SHAP attributions.
 **Part C — Customer Intelligence:** K-Means customer segmentation, unsupervised abnormal-basket anomaly detection (`IsolationForest` / `LocalOutlierFactor` vs. IQR baseline), and an item-based collaborative filtering restaurant recommender.
 **Part D — Support Assistant:** Zero-shot vs. few-shot ticket triage, hybrid retrieval-augmented policy Q&A (BM25 + ChromaDB dense + RRF + cross-encoder re-ranker), input/output guardrails, out-of-scope refusal testing, and faithfulness judge scoring.
 **Part E — Serving, MLOps & Responsible AI:** Containerised FastAPI service wrapping the Part B models and Part D assistant, automated pre-deployment release gates, JSONL prediction logging, PSI/KS drift checks, subgroup fairness audits, and model cards.

## Environment & Stack

 **OS / Python:** `<e.g., Windows 11 / Ubuntu 22.04 / macOS, Python 3.12>`
 **Dependencies:** Pinned in `requirements.txt` (NumPy, pandas, SciPy, scikit-learn, imbalanced-learn, XGBoost, SHAP, PyTorch CPU, joblib, FastAPI, Uvicorn, Pydantic, httpx, Hugging Face `transformers` & `sentence-transformers`, ChromaDB, `rank-bm25`, `langchain-text-splitters`).
 **Part D Backends / Fallbacks:**
  - Dense retrieval: `sentence-transformers/all-MiniLM-L6-v2` via local ChromaDB (automatic TF-IDF cosine fallback if offline).
  - Re-ranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (falls back cleanly to hybrid RRF if unavailable).
  - Triage / Answer / Judge: Deterministic CPU-safe stub matching the prompt-engineered classifier and RAG signatures in `prompts/`.
 **Setup:**
  ```bash
  python -m venv .venv
  source .venv/bin/activate  # On Windows: .venv\Scripts\activate
  pip install -r requirements.txt

README.md     requirements.txt     Dockerfile     .dockerignore     .gitignore
data/         generate_data.py, generated CSV/JSON files, train/test splits, oos_questions.json
src/          cleaning.py, features.py, support_assistant.py
scripts/      partA_clean_and_audit.py, partB_eta.py, partB_cancel.py, partB_neural.py,
              partC_customer_intelligence.py, partD_build_index.py, partD_support_assistant.py,
              partE_mlops_and_fairness.py
reports/      partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md,
              partB_neural_challenger.md, partC_customer_intelligence.md,
              partD_support_assistant.md, partE_serving_and_responsible_ai.md
experiments/  experiment_log.csv
models/       eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/          main.py (FastAPI service)
guardrails/   input_guard.py, output_guard.py
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/         predictions.jsonl (runtime only; gitignored)
chroma_store/ persisted ChromaDB collection (rebuilt by script; gitignored)


Dataset & Data DictionaryAll raw files are generated deterministically by data/generate_data.py (seed = 2026).
data/orders.csv (Raw, deliberately dirty — 12,400 rows; 12,000 unique order_id
s + 400 exact duplicates)

Column                Type (Raw → Clean)            Description

order_id                    int                    Unique order identifier (100001 to 112000).
customer_id                 int                    Foreign key joining to customers.csv.
restaurant_id               int                    Foreign key joining to restaurants.csv.
order_ts            str → datetime                 Order timestamp stored in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM).
city                        str                    Delivery city (Bengaluru, Mumbai, Delhi, Hyderabad, Pune); raw file contains case noise, stray spaces, and "Bangalore".
items                       int                    Number of items in the basket (raw file contains 25 impossible 0-item rows and 120 injected large baskets of 25–39 items).
order_value_inr      object → float                Basket value in Indian Rupees; raw file stores some rows as text such as INR 1,240.
distance_km                float                   Restaurant-to-customer distance in km (raw file contains missing values and 15 impossible -1.0 rows).
prep_time_min              float                   Kitchen preparation time in minutes (contains missing values).
rider_load                 float                   Number of active orders already assigned to the rider (contains missing values).
weatherstrWeather condition (clear, rain, heavy_rain, or literal text NA representing missing).payment_modestrPayment method (upi, card, cod, wallet).promo_usedint (0/1)Whether a promotional code was applied to the order.delivery_time_minfloatActual delivery time in minutes; target variable for Part B, Stage 1 (ETA regression).cancelledint (0/1)Whether the order was cancelled (~6.53% positive rate); target variable for Part B, Stage 2 (cancellation risk).refund_issuedint (0/1)Post-outcome refund flag (deliberately leaky feature; excluded from all predictive models).
