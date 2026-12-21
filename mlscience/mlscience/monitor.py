"""Batch monitoring: data quality, PSI drift and model performance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import read_csv
from .features import FEATURE_NAMES, transform
from .model import RidgeRegressor


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if np.allclose(reference, reference[0]) and np.allclose(current, current[0]):
        return 0.0 if np.isclose(reference[0], current[0]) else 20.0
    lo = min(float(reference.min()), float(current.min()))
    hi = max(float(reference.max()), float(current.max()))
    if np.isclose(lo, hi):
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    if len(edges) < 3:
        return 0.0
    a, _ = np.histogram(reference, bins=edges)
    b, _ = np.histogram(current, bins=edges)
    a = np.maximum(a / max(len(reference), 1), 1e-6)
    b = np.maximum(b / max(len(current), 1), 1e-6)
    return float(np.sum((b - a) * np.log(b / a)))


def run(data_path: str | Path, model_dir: str | Path, out_path: str | Path) -> dict:
    rows = read_csv(data_path)
    x, y, _ = transform(rows)
    model_dir = Path(model_dir)
    model = RidgeRegressor.load(model_dir / "model.pkl")
    ref = np.load(model_dir / "reference.npz")
    pred = model.predict(x)
    err = pred - y
    reference = ref["samples"]
    drift = {name: psi(reference[:, i], x[:, i]) for i, name in enumerate(FEATURE_NAMES)}
    result = {"rows": len(rows), "data_quality": {"missing_rows": sum(any(v == "" for v in row.values()) for row in rows), "finite_features": bool(np.isfinite(x).all())}, "performance": {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}, "psi": drift, "max_psi": max(drift.values()), "recommend_retrain": bool(max(drift.values()) > 0.20)}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
