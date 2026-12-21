"""Retraining gate based on drift and performance thresholds."""
from __future__ import annotations

import json
from pathlib import Path

from .monitor import run
from .train import train


def retrain(data: str | Path, model_dir: str | Path, report_path: str | Path, max_mae: float = 12.0, max_psi: float = .20, force: bool = False) -> dict:
    model_dir, report_path = Path(model_dir), Path(report_path)
    monitoring_path = report_path.with_name("monitoring_before_retrain.json")
    report = run(data, model_dir, monitoring_path)
    should = force or report["performance"]["mae"] > max_mae or report["max_psi"] > max_psi
    result = {"triggered": should, "reason": "manual" if force else "mae_or_drift_threshold", "monitoring": report}
    if should:
        result["training"] = train(data, model_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
