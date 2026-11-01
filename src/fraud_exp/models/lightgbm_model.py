from __future__ import annotations

import logging
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from fraud_exp.models.base import FitResult

log = logging.getLogger(__name__)

# Devices that failed once in this process. Later fits skip them, so an HPO study does not
# retry CUDA and repeat the warning in every trial.
_UNAVAILABLE: set[str] = set()


class LightGBMModel:
    name = "lightgbm"
    inference_device = "cpu"   # device used by predict_proba, logged as latency_device

    def __init__(self, params: dict, seed: int):
        self.params = {
            "n_estimators": 2000, "learning_rate": 0.05, "num_leaves": 127,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
            "early_stopping_rounds": 100, "device_type": "cuda", "verbose": -1, **params,
        }
        self.seed = seed
        self.clf: lgb.LGBMClassifier | None = None
        self.device = self.params["device_type"]
        self.callbacks: list = []   # e.g. an Optuna pruning callback

    def _fit(self, train, val, device: str):
        p = {**self.params, "device_type": device}
        stop = p.pop("early_stopping_rounds")
        clf = lgb.LGBMClassifier(random_state=self.seed, **p)
        clf.fit(train.X, train.y, eval_set=[(val.X, val.y)], eval_metric="average_precision",
                callbacks=[lgb.early_stopping(stop, verbose=False), *self.callbacks])
        return clf

    def fit(self, train, val, cfg: dict) -> FitResult:
        t0 = time.perf_counter()
        device = "cpu" if self.device in _UNAVAILABLE else self.device
        try:
            self.clf = self._fit(train, val, device)
        except lgb.basic.LightGBMError as e:
            if device == "cpu":
                raise
            log.warning("LightGBM %s failed (%s). Falling back to CPU for the rest of this "
                        "process.", device, e)
            _UNAVAILABLE.add(device)
            device = "cpu"
            self.clf = self._fit(train, val, device)
        self.device = device
        hist = self.clf.evals_result_["valid_0"]["average_precision"]
        return FitResult(best_iteration=int(self.clf.best_iteration_),
                         n_params=int(self.clf.booster_.num_trees()),
                         train_seconds=time.perf_counter() - t0, device=device,
                         history={"val_average_precision": [float(v) for v in hist]},
                         extra={"n_params_meaning": "trees"})

    def predict_proba(self, X) -> np.ndarray:
        return self.clf.predict_proba(X, num_iteration=self.clf.best_iteration_)[:, 1]

    def save(self, path: Path) -> None:
        booster = self.clf.booster_
        booster.save_model(str(path / "model.txt"), num_iteration=self.clf.best_iteration_)

    def load(self, path: Path) -> None:
        booster = lgb.Booster(model_file=str(path / "model.txt"))
        self.clf = _BoosterWrapper(booster)


class _BoosterWrapper:
    """Minimal predict_proba wrapper around a loaded Booster."""

    best_iteration_ = None

    def __init__(self, booster):
        self.booster_ = booster

    def predict_proba(self, X, num_iteration=None):
        p = self.booster_.predict(X)
        return np.column_stack([1 - p, p])
