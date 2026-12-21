"""Training, evaluation and artifact creation."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import fingerprint, read_csv
from .features import FEATURE_NAMES, transform
from .model import RidgeRegressor


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))), "mape_pct": float(np.mean(np.abs(err) / np.maximum(np.abs(y), 1e-6)) * 100)}


def train(data_path: str | Path, out_dir: str | Path, alpha: float = 1.0) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(data_path)
    x, y, timestamps = transform(rows)
    n = len(x)
    train_end, val_end = int(n * .70), int(n * .85)
    model = RidgeRegressor(alpha).fit(x[:train_end], y[:train_end])
    pred_train = model.predict(x[:train_end])
    pred_val = model.predict(x[train_end:val_end])
    pred_test = model.predict(x[val_end:])
    baseline = np.full(len(y[val_end:]), np.mean(y[:train_end]))
    report = {
        "model": "ridge_numpy",
        "alpha": alpha,
        "features": FEATURE_NAMES,
        "rows": {"total": n, "train": train_end, "validation": val_end - train_end, "test": n - val_end},
        "windows": {"train_start": timestamps[0], "train_end": timestamps[train_end - 1], "test_start": timestamps[val_end]},
        "metrics": {"train": metrics(y[:train_end], pred_train), "validation": metrics(y[train_end:val_end], pred_val), "test": metrics(y[val_end:], pred_test), "test_mean_baseline": metrics(y[val_end:], baseline)},
        "quality_gate": {"beats_mean_baseline": bool(metrics(y[val_end:], pred_test)["mae"] < metrics(y[val_end:], baseline)["mae"]), "max_accepted_test_mae": 20.0},
        "data_sha256": fingerprint(data_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    model.save(out / "model.pkl")
    (out / "metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(out / "reference.npz", mean=x[:train_end].mean(axis=0), std=x[:train_end].std(axis=0), samples=x[:train_end], feature_names=np.asarray(FEATURE_NAMES))
    return report
