from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from fraud_exp.models.base import FitResult


class LogRegModel:
    name = "logreg"
    inference_device = "cpu"   # device used by predict_proba, logged as latency_device

    def __init__(self, params: dict, seed: int):
        self.params = {"C": 1.0, "max_iter": 300, **params}
        self.seed = seed
        self.clf: LogisticRegression | None = None

    def fit(self, train, val, cfg: dict) -> FitResult:
        t0 = time.perf_counter()
        self.clf = LogisticRegression(random_state=self.seed, **self.params)
        self.clf.fit(train.X.to_numpy(), train.y)
        n = self.clf.coef_.size + self.clf.intercept_.size
        return FitResult(n_params=int(n), train_seconds=time.perf_counter() - t0, device="cpu",
                         best_iteration=int(np.max(self.clf.n_iter_)))

    def predict_proba(self, X) -> np.ndarray:
        X = X.to_numpy() if hasattr(X, "to_numpy") else X
        return self.clf.predict_proba(X)[:, 1]

    def save(self, path: Path) -> None:
        joblib.dump(self.clf, path / "model.joblib")

    def load(self, path: Path) -> None:
        self.clf = joblib.load(path / "model.joblib")
