"""Deterministic, offline-friendly demand data and CSV I/O."""
from __future__ import annotations

import csv
import hashlib
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


FIELDS = ["timestamp", "temperature_c", "humidity_pct", "holiday", "demand_mw"]


def generate_dataset(path: str | Path, hours: int = 13104, seed: int = 42) -> Path:
    """Generate an hourly demand series with observable covariates."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows: list[dict[str, object]] = []
    for i in range(hours):
        ts = start + timedelta(hours=i)
        hour = ts.hour
        dow = ts.weekday()
        day = i / 24.0
        temp = 18 + 9 * math.sin(2 * math.pi * (day - 30) / 365.25) + 6 * math.sin(2 * math.pi * (hour - 14) / 24) + rng.normal(0, 1.3)
        humidity = float(np.clip(58 - 0.8 * (temp - 18) + rng.normal(0, 4), 20, 95))
        holiday = int((ts.month, ts.day) in {(1, 1), (5, 1), (9, 18), (12, 25)})
        working = 1.0 if dow < 5 and not holiday else 0.72
        daily = 32 * math.sin(2 * math.pi * (hour - 8) / 24) + 12 * math.sin(4 * math.pi * (hour - 5) / 24)
        weekly = 9 * math.sin(2 * math.pi * i / (24 * 7))
        temperature_load = 1.9 * max(temp - 20, 0) + 1.1 * max(14 - temp, 0)
        regime = 0.018 * max(i - hours * 0.72, 0)
        demand = 218 + working * 42 + daily + weekly + temperature_load + regime + rng.normal(0, 5.5)
        rows.append({"timestamp": ts.isoformat(), "temperature_c": round(temp, 4), "humidity_pct": round(humidity, 4), "holiday": holiday, "demand_mw": round(demand, 4)})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fingerprint(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
