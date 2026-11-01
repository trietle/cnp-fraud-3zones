"""Common model contract. Classical and neural models share it."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from fraud_exp.data.loading import Dataset


@dataclass
class FitResult:
    best_iteration: int | None = None
    n_params: int | None = None
    train_seconds: float = 0.0
    device: str = "cpu"
    history: dict[str, list[float]] = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


class ResearchModel(Protocol):
    name: str
    inference_device: str   # "cpu" or "cuda", where predict_proba runs

    def fit(self, train: Dataset, val: Dataset, cfg: dict) -> FitResult: ...
    def predict_proba(self, X) -> np.ndarray: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...


def build_model(model_cfg: dict, seed: int) -> ResearchModel:
    name = model_cfg["name"]
    params = dict(model_cfg.get("params", {}))
    if name == "lightgbm":
        from fraud_exp.models.lightgbm_model import LightGBMModel

        return LightGBMModel(params, seed)
    if name == "xgboost":
        from fraud_exp.models.xgboost_model import XGBoostModel

        return XGBoostModel(params, seed)
    if name == "catboost":
        from fraud_exp.models.catboost_model import CatBoostModel

        return CatBoostModel(params, seed)
    if name == "logreg_embed":
        from fraud_exp.models.neural.mlp_model import LogRegEmbedModel

        return LogRegEmbedModel(params, seed)
    if name == "mlp":
        from fraud_exp.models.neural.mlp_model import MLPModel

        return MLPModel(params, seed)
    if name == "resnet_attn":
        from fraud_exp.models.neural.mlp_model import ResNetAttnModel

        return ResNetAttnModel(params, seed)
    raise ValueError(f"Unknown model '{name}'")
