"""Leakage-safe calendar, weather and lag features."""
from __future__ import annotations

import math
from datetime import datetime
from typing import Iterable

import numpy as np


FEATURE_NAMES = ["temp", "humidity", "holiday", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "lag_1", "lag_24", "rolling_24"]


def transform(rows: Iterable[dict[str, str]], require_target: bool = True) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    rows = list(rows)
    if len(rows) < 25:
        raise ValueError("At least 25 ordered rows are required for lag features")
    demand = np.array([float(r["demand_mw"]) for r in rows], dtype=float)
    values: list[list[float]] = []
    targets: list[float] = []
    timestamps: list[str] = []
    for i, row in enumerate(rows):
        ts = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
        if i < 24:
            continue
        hour = ts.hour
        dow = ts.weekday()
        values.append([
            float(row["temperature_c"]), float(row["humidity_pct"]), float(row["holiday"]),
            math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
            math.sin(2 * math.pi * dow / 7), math.cos(2 * math.pi * dow / 7),
            demand[i - 1], demand[i - 24], float(np.mean(demand[i - 24:i])),
        ])
        targets.append(demand[i])
        timestamps.append(row["timestamp"])
    return np.asarray(values), np.asarray(targets) if require_target else None, timestamps
