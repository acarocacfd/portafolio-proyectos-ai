"""Command-line entry points for the complete MLOps loop."""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import generate_dataset
from .monitor import run
from .retrain import retrain
from .train import train


def main(argv=None):
    parser = argparse.ArgumentParser(description="MLScience demand forecasting pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("data"); p.add_argument("--out", default="artifacts/data.csv"); p.add_argument("--hours", type=int, default=13104)
    p = sub.add_parser("train"); p.add_argument("--data", default="artifacts/data.csv"); p.add_argument("--out", default="artifacts/model")
    p = sub.add_parser("monitor"); p.add_argument("--data", default="artifacts/data.csv"); p.add_argument("--model", default="artifacts/model"); p.add_argument("--out", default="artifacts/monitoring.json")
    p = sub.add_parser("retrain"); p.add_argument("--data", default="artifacts/data.csv"); p.add_argument("--model", default="artifacts/model"); p.add_argument("--out", default="artifacts/retrain.json"); p.add_argument("--max-mae", type=float, default=12.0); p.add_argument("--max-psi", type=float, default=.20); p.add_argument("--force", action="store_true")
    p = sub.add_parser("pipeline"); p.add_argument("--out", default="artifacts")
    a = parser.parse_args(argv)
    if a.command == "data": print(generate_dataset(a.out, a.hours))
    elif a.command == "train": print(train(a.data, a.out))
    elif a.command == "monitor": print(run(a.data, a.model, a.out))
    elif a.command == "retrain": print(retrain(a.data, a.model, a.out, a.max_mae, a.max_psi, a.force))
    else:
        root = Path(a.out); data = generate_dataset(root / "data.csv"); print(train(data, root / "model")); print(run(data, root / "model", root / "monitoring.json"))
