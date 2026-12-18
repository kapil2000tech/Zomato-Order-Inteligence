"""Part E: Lightweight JSONL prediction logger for the FastAPI service."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "predictions.jsonl")


def log_prediction(endpoint: str, payload: dict[str, Any], response: dict[str, Any], latency_ms: float) -> None:
    """Append one structured prediction record to logs/predictions.jsonl."""
    os.makedirs(LOG_DIR, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "latency_ms": round(float(latency_ms), 2),
        "input": payload,
        "output": response,
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")