from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from fraud_exp.models.base import FitResult

log = logging.getLogger(__name__)


class XGBoostModel:
    name = "xgboost"
    inference_device = "cpu"   # device used by predict_proba, logged as latency_device

    def __init__(self, params: dict, seed: int):
        self.params = {
            "n_estimators": 2000, "learning_rate": 0.05, "max_depth": 8,
            "subsample": 0.8, "colsample_bytree": 0.8, "early_stopping_rounds": 100,
            "device": "cuda", **params,
        }
        self.seed = seed
        self.clf: xgb.XGBClassifier | None = None
        self.device = self.params["device"]
        self.callbacks: list = []   # e.g. an Optuna pruning callback

    def _fit(self, train, val, device: str):
        p = {**self.params, "device": device}
        clf = xgb.XGBClassifier(tree_method="hist", eval_metric="aucpr", random_state=self.seed,
                                callbacks=list(self.callbacks) or None, **p)
        clf.fit(train.X, train.y, eval_set=[(val.X, val.y)], verbose=False)
        return clf

    def fit(self, train, val, cfg: dict) -> FitResult:
        t0 = time.perf_counter()
        device = self.device
        try:
            self.clf = self._fit(train, val, device)
        except xgb.core.XGBoostError as e:
            if device != "cuda":
                raise
            log.warning("XGBoost CUDA failed (%s). Falling back to CPU.", e)
            device = "cpu"
            self.clf = self._fit(train, val, device)
        self.device = device
        # Inputs are CPU pandas frames. Predicting with a cuda booster on CPU data triggers a
        # slow DMatrix fallback and a warning, so inference runs on the CPU. Training stays on
        # the device above. Reported inference latency is therefore CPU latency.
        self.clf.get_booster().set_param({"device": "cpu"})
        evals = self.clf.evals_result()["validation_0"]["aucpr"]
        n_trees = self.clf.get_booster().num_boosted_rounds()
        return FitResult(best_iteration=int(self.clf.best_iteration), n_params=int(n_trees),
                         train_seconds=time.perf_counter() - t0, device=device,
                         history={"val_aucpr": [float(v) for v in evals]},
                         extra={"n_params_meaning": "boosted rounds"})

    def predict_proba(self, X) -> np.ndarray:
        return self.clf.predict_proba(X, iteration_range=(0, self.clf.best_iteration + 1))[:, 1]

    def save(self, path: Path) -> None:
        self.clf.save_model(path / "model.json")

    def load(self, path: Path) -> None:
        self.clf = xgb.XGBClassifier()
        self.clf.load_model(path / "model.json")
