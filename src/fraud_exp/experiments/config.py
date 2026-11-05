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


def data_override() -> list[str]:
    """FRAUD_DATASET (ieee-cis or sparkov) selects the file configs/data/<dataset>.yaml."""
    dataset = os.environ.get("FRAUD_DATASET")
    return [f"data={dataset.replace('-', '_')}"] if dataset else []


def tuned_override(overrides: list[str], name: str) -> list[str]:
    """Own hyperparameters of a dataset. configs/model/ holds the values tuned on IEEE-CIS.

    For another dataset, the file configs/tuned/<dataset>/<model>.yaml (package model) is added
    after the model group when it exists. Overrides from the command line still win.
    """
    dataset = os.environ.get("FRAUD_DATASET")
    if not dataset or dataset == "ieee-cis":
        return []
    defaults = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / f"{name}.yaml"))["defaults"]
    model = next(d["model"] for d in defaults if isinstance(d, dict) and "model" in d)
    model = next((o[6:] for o in reversed(overrides) if o.startswith("model=")), model)
    if (CONFIG_DIR / "tuned" / dataset / f"{model}.yaml").exists():
        return [f"+tuned/{dataset}={model}"]
    return []


def load_config(overrides: list[str] | None = None, name: str = "config") -> dict:
    overrides = list(overrides or [])
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name=name, overrides=[*data_override(),
                                                   *tuned_override(overrides, name), *overrides])
    return OmegaConf.to_container(cfg, resolve=True)
