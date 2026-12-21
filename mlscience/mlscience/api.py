"""FastAPI inference service with lightweight Prometheus metrics."""
from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .features import transform
from .model import RidgeRegressor


MODEL_DIR = Path(os.getenv("MLSCIENCE_MODEL_DIR", "artifacts/model"))
app = FastAPI(title="MLScience Demand Forecast", version="0.1.0")
REQUESTS = 0
ERRORS = 0
LATENCY_MS: list[float] = []
MODEL: RidgeRegressor | None = None


class PredictionRequest(BaseModel):
    timestamp: str
    temperature_c: float
    humidity_pct: float
    holiday: int = 0
    lag_1: float
    lag_24: float
    rolling_24: float


def _features(req: PredictionRequest) -> np.ndarray:
    ts = datetime.fromisoformat(req.timestamp.replace("Z", "+00:00"))
    # Build an already-materialized feature vector so online inference uses the same schema.
    import math
    hour, dow = ts.hour, ts.weekday()
    return np.asarray([[req.temperature_c, req.humidity_pct, req.holiday, math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24), math.sin(2 * math.pi * dow / 7), math.cos(2 * math.pi * dow / 7), req.lag_1, req.lag_24, req.rolling_24]], dtype=float)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_exists": (MODEL_DIR / "model.pkl").exists(), "model_loaded": MODEL is not None, "model_dir": str(MODEL_DIR)}


@app.post("/predict")
def predict(req: PredictionRequest) -> dict:
    global REQUESTS, ERRORS
    started = time.perf_counter()
    REQUESTS += 1
    try:
        global MODEL
        if MODEL is None and (MODEL_DIR / "model.pkl").exists():
            MODEL = RidgeRegressor.load(MODEL_DIR / "model.pkl")
        if MODEL is None:
            raise HTTPException(status_code=503, detail="Model artifact not found")
        value = float(MODEL.predict(_features(req))[0])
        return {"prediction_mw": value, "timestamp": req.timestamp}
    except HTTPException:
        ERRORS += 1
        raise
    except Exception as exc:
        ERRORS += 1
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        LATENCY_MS.append((time.perf_counter() - started) * 1000)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    avg = sum(LATENCY_MS) / len(LATENCY_MS) if LATENCY_MS else 0.0
    return "\n".join([f"mlscience_requests_total {REQUESTS}", f"mlscience_errors_total {ERRORS}", f"mlscience_latency_ms_avg {avg:.6f}", ""])
