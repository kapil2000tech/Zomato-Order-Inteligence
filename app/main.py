"""Part E: FastAPI service for ETA, Cancellation Risk, and Support Assistant."""

from __future__ import annotations

import json
import time
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from mlops.monitoring import log_prediction
from src.support_assistant import SupportAssistant

app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    version="1.0.0",
    description="Serves ETA regression, cost-thresholded cancellation risk, and guarded RAG support.",
)

# Load artifacts once at startup
eta_pipeline = joblib.load("models/eta_pipeline.joblib")
cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
    cancel_meta = json.load(f)
CANCEL_THRESHOLD = float(cancel_meta["threshold"])

assistant = SupportAssistant(use_cross_encoder=False)


class OrderRequest(BaseModel):
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1, le=50)
    order_value_inr: float = Field(..., gt=0)
    distance_km: Optional[float] = Field(None, gt=0)
    prep_time_min: Optional[float] = Field(None, gt=0)
    rider_load: Optional[float] = Field(None, ge=0)
    weather: Optional[Literal["clear", "rain", "heavy_rain"]] = "clear"
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(0, ge=0, le=1)
    order_ts: str = Field("2026-03-15 20:15", description="YYYY-MM-DD HH:MM")


class SupportRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "eta_model_loaded": eta_pipeline is not None,
        "cancel_model_loaded": cancel_pipeline is not None,
        "cancel_threshold": CANCEL_THRESHOLD,
        "dense_backend": assistant.dense_backend,
    }


@app.post("/predict/eta")
def predict_eta(req: OrderRequest) -> dict:
    t0 = time.perf_counter()
    df = pd.DataFrame([req.model_dump()])
    pred_min = float(eta_pipeline.predict(df)[0])
    resp = {"predicted_delivery_time_min": round(pred_min, 2)}
    log_prediction("/predict/eta", req.model_dump(), resp, (time.perf_counter() - t0) * 1000.0)
    return resp


@app.post("/predict/cancel")
def predict_cancel(req: OrderRequest) -> dict:
    t0 = time.perf_counter()
    df = pd.DataFrame([req.model_dump()])
    prob = float(cancel_pipeline.predict_proba(df)[0, 1])
    high_risk = bool(prob >= CANCEL_THRESHOLD)
    resp = {
        "cancellation_probability": round(prob, 4),
        "threshold": CANCEL_THRESHOLD,
        "high_risk_flag": high_risk,
    }
    log_prediction("/predict/cancel", req.model_dump(), resp, (time.perf_counter() - t0) * 1000.0)
    return resp


@app.post("/support/triage")
def support_triage(req: SupportRequest) -> dict:
    t0 = time.perf_counter()
    category = assistant.triage_ticket(req.text, mode="few_shot")
    resp = {"category": category}
    log_prediction("/support/triage", req.model_dump(), resp, (time.perf_counter() - t0) * 1000.0)
    return resp


@app.post("/support/ask")
def support_ask(req: SupportRequest) -> dict:
    t0 = time.perf_counter()
    resp = assistant.answer_question(req.text)
    log_prediction("/support/ask", req.model_dump(), resp, (time.perf_counter() - t0) * 1000.0)
    return resp