"""Small, explainable ridge regressor implemented with NumPy."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


class RidgeRegressor:
    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgeRegressor":
        self.mean_ = x.mean(axis=0)
        self.scale_ = x.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        z = (x - self.mean_) / self.scale_
        design = np.column_stack([np.ones(len(z)), z])
        reg = np.eye(design.shape[1]) * self.alpha
        reg[0, 0] = 0.0
        self.coef_ = np.linalg.solve(design.T @ design + reg, design.T @ y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Model is not fitted")
        z = (x - self.mean_) / self.scale_
        return np.column_stack([np.ones(len(z)), z]) @ self.coef_

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path: str | Path) -> "RidgeRegressor":
        with Path(path).open("rb") as fh:
            return pickle.load(fh)
