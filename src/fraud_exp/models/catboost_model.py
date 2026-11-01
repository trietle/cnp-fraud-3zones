from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_exp.models.base import FitResult

log = logging.getLogger(__name__)


class CatBoostModel:
    """CatBoost with native categorical handling.

    The ordinal code columns (Dataset.cat_columns) are passed as categorical features. Their
    codes are cast to int and unknown values become -1 (CatBoost has no NaN for categoricals).
    Numerics keep NaN. Use with preprocess encoding=ordinal, impute=false.
    """

    name = "catboost"
    inference_device = "cpu"

    def __init__(self, params: dict, seed: int):
        self.params = {"iterations": 2000, "learning_rate": 0.05, "depth": 8,
                       "early_stopping_rounds": 100, "task_type": "GPU", **params}
        self.seed = seed
        self.clf = None
        self.cat_cols: list[str] = []
        self.callbacks: list = []   # CatBoost callbacks with after_iteration(info), e.g. a pruner

    def _frame(self, X):
        """Only the categorical columns are converted, so peak memory is one extra copy of them."""
        if not self.cat_cols:
            return X
        cats = X[self.cat_cols].fillna(-1).astype("int64")
        return pd.concat([cats, X.drop(columns=self.cat_cols)], axis=1)[list(X.columns)]

    def _fit(self, train, val, task_type: str):
        from catboost import CatBoostClassifier, Pool

        p = {**self.params, "task_type": task_type}
        if task_type == "CPU":
            p.pop("devices", None)
        clf = CatBoostClassifier(random_seed=self.seed, eval_metric="PRAUC", verbose=False,
                                 allow_writing_files=False, **p)
        tr = Pool(self._frame(train.X), train.y, cat_features=self.cat_cols)
        va = Pool(self._frame(val.X), val.y, cat_features=self.cat_cols)
        cbs = self.callbacks or None
        if cbs and task_type != "CPU":
            log.warning("CatBoost does not support callbacks on GPU. Running without pruning.")
            cbs = None
        clf.fit(tr, eval_set=va, use_best_model=True, callbacks=cbs)
        for cb in self.callbacks:
            getattr(cb, "finish", lambda: None)()   # lets a pruning callback raise after fit
        return clf

    def fit(self, train, val, cfg: dict) -> FitResult:
        self.cat_cols = list(getattr(train, "cat_columns", None) or [])
        t0 = time.perf_counter()
        device = self.params["task_type"]
        try:
            self.clf = self._fit(train, val, device)
        except Exception as e:   # catboost raises CatBoostError for unsupported GPU setups
            if device == "CPU":
                raise
            log.warning("CatBoost %s failed (%s). Falling back to CPU.", device, e)
            device = "CPU"
            self.clf = self._fit(train, val, device)
        hist = self.clf.get_evals_result()["validation"]["PRAUC"]
        return FitResult(best_iteration=int(self.clf.get_best_iteration()),
                         n_params=int(self.clf.tree_count_),
                         train_seconds=time.perf_counter() - t0, device=device.lower(),
                         history={"val_prauc": [float(v) for v in hist]},
                         extra={"n_params_meaning": "trees"})

    def predict_proba(self, X) -> np.ndarray:
        return self.clf.predict_proba(self._frame(X))[:, 1]

    def save(self, path: Path) -> None:
        self.clf.save_model(str(path / "model.cbm"))
        (path / "cat_cols.json").write_text(json.dumps(self.cat_cols))

    def load(self, path: Path) -> None:
        from catboost import CatBoostClassifier

        self.clf = CatBoostClassifier()
        self.clf.load_model(str(path / "model.cbm"))
        self.cat_cols = json.loads((path / "cat_cols.json").read_text())
