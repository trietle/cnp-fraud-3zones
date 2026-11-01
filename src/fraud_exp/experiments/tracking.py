"""MLflow is the only tracking backend."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from contextlib import contextmanager
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).parent
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def config_hash(cfg_dict: dict) -> str:
    blob = json.dumps(cfg_dict, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def env_info() -> dict:
    import sklearn

    info = {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__, "mlflow": mlflow.__version__}
    for mod in ("torch", "xgboost", "lightgbm", "optuna"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            pass
    try:
        import torch

        info["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        info["device"] = "cpu"
    return info


def run_name(stage: str, model: str, variant: str, seed: int) -> str:
    return f"{stage}/{model}/{variant}/s{seed}"


@contextmanager
def start_run(
    tracking_uri: str,
    experiment: str,
    name: str,
    tags: dict,
    nested: bool = False,
    artifact_root: str | None = None,
):
    """Use a database URI like sqlite:///mlflow.db. The file store is deprecated."""
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=artifact_root)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name, nested=nested) as run:
        mlflow.set_tags({**{k: str(v) for k, v in tags.items()}, "git_commit": git_hash()})
        mlflow.set_tags({f"env.{k}": v for k, v in env_info().items()})
        yield run


def log_params(params: dict) -> None:
    flat = {}

    def rec(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                rec(v, f"{prefix}{k}.")
            else:
                flat[f"{prefix}{k}"] = str(v)[:500]

    rec(params)
    mlflow.log_params(flat)


def log_metrics(metrics: dict, prefix: str = "", step: int | None = None) -> None:
    clean = {f"{prefix}{k}": float(v) for k, v in metrics.items()
             if isinstance(v, int | float | np.number) and np.isfinite(v)}
    mlflow.log_metrics(clean, step=step)


def log_predictions(ids, y, p, split: str, tmp_dir: Path) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_dir / f"predictions_{split}.parquet"
    pd.DataFrame({"TransactionID": ids, "y_true": y, "proba": p}).to_parquet(path, index=False)
    mlflow.log_artifact(str(path), "predictions")
    return path


def find_finished_run(tracking_uri: str, experiment: str, stage: str, config_hash: str,
                      variant: str, seed: int):
    """Return the newest FINISHED run with the same stage, config hash, variant and seed."""
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        return None
    runs = mlflow.search_runs(
        experiment_names=[experiment], max_results=1, order_by=["attributes.start_time DESC"],
        filter_string=(f"attributes.status = 'FINISHED' and tags.stage = '{stage}' and "
                       f"tags.config_hash = '{config_hash}' and tags.variant = '{variant}' "
                       f"and tags.seed = '{seed}'"),
        output_format="list")
    return runs[0] if runs else None
