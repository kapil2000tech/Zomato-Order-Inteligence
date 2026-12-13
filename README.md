# Zomato Order Intelligence Platform

End-to-end machine learning, retrieval-augmented support, and MLOps system for a fictional food-delivery platform. All data is synthetic and deterministically generated (`seed = 2026`) by `data/generate_data.py`; no real Zomato data, policy, or system is involved.

# System Overview

- **Part A — Data Foundation & Statistical Audit:** Cleans deliberate data defects in `orders.csv`, enforces strict assertions, creates a stratified 80/20 split (`seed = 42`), flags training-only IQR outliers, imputes missing values, verifies NumPy vs. pandas parity, and runs exploratory and hypothesis tests.
- **Part B — Predictive Modelling:** Delivery-time (ETA) regression (Stage 1), cost-sensitive cancellation-risk classification (Stage 2), and a PyTorch neural-network challenger (Stage 3) evaluated on the same Part A split.
- **Part C — Customer Intelligence:** Customer segmentation, abnormal-basket anomaly detection, and item-based restaurant recommendation.
- **Part D — Support Assistant:** Ticket triage, hybrid retrieval-augmented policy Q&A over the help-centre corpus, input/output guardrails, and evaluation.
- **Part E — Serving, MLOps & Responsible AI:** Containerised FastAPI service wrapping Part B models and the Part D assistant, release gates, prediction logging, drift checks, fairness audit, and model cards.

# Environment & Stack

 **Python:** 3.11 / 3.12 (CPU-only)
  **Dependencies:** Pinned in requirements.txt` (NumPy, pandas, SciPy, scikit-learn, imbalanced-learn, XGBoost, SHAP, PyTorch CPU, joblib, FastAPI, Uvicorn, Pydantic, httpx, Hugging Face `transformers` & `sentence-transformers`, ChromaDB, `rank-bm25`).
 **Setup:**
  ```bash
  python -m venv .venv
  source .venv/bin/activate  # On Windows: .venv\Scripts\activate
  pip install -r requirements.txt


README.md        requirements.txt       Dockerfile       .dockerignore        .gitignore
data/         generate_data.py, generated CSV/JSON files, train/test splits, oos_questions.json
src/          cleaning.py, features.py, and shared modules
scripts/      runnable scripts for Parts A through E
reports/      Markdown reports for Parts A through E
experiments/  experiment_log.csv
models/       saved model artifacts and cancellation threshold JSON (each under 25 MB)
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/          main.py (FastAPI service)
guardrails/   input_guard.py, output_guard.py
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/         predictions.jsonl (runtime only; gitignored)
chroma_store/ persisted ChromaDB collection (rebuilt by script; gitignored)

