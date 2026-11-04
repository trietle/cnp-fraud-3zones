"""Hydra config composition via the compose API.

@hydra.main is not used because Hydra 1.3.2's CLI parser crashes on Python 3.14
(argparse rejects its lazy shell-completion help). Overrides use the same
Hydra syntax, for example: model=xgboost seed=1 threshold.strategy=max_mcc
"""

from __future__ import annotations

import os
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


def load_config(overrides: list[str] | None = None, name: str = "config") -> dict:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name=name, overrides=overrides or [])
    cfg = OmegaConf.to_container(cfg, resolve=True)
    dataset = os.environ.get("FRAUD_DATASET")   # raw data in <data root>/<dataset>
    if dataset:                                  # split in <data root>/<dataset>/processed
        cfg["data"]["raw_subdir"], cfg["data"]["split_subdir"] = dataset, f"{dataset}/processed"
    return cfg
