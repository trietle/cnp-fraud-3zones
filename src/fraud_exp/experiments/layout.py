"""Folder layout of all inputs and outputs. It can sit on a local disk or on a mounted Google Drive.

    <project root>/datasets/                  raw data and splits (FRAUD_DATA_ROOT overrides it)
        <dataset>/                            raw files (ieee-cis, sparkov)
        <dataset>/processed/                  train / val / test parquet and fingerprint.json
    <OUT_ROOT>_<RUN_SUFFIX>/                  the results folder (DRIVE_ROOT)
        mlflow.db                             MLflow run history
        mlruns/                               MLflow artifacts
        tier1_seed_<seed>/models/             lightgbm.txt xgboost.json catboost.cbm <net>.pt
        tier1_seed_<seed>/models/checkpoints/ <model>/last.pt, used to resume the network training
        tier1_seed_<seed>/preds/              <model>_val.npy <model>_test.npy
        tier1_seed_<seed>/metrics/            <model>.json, <model>_frozen.json, <model>_test.json
                                              and the csv / npz files of the analysis
        tier1_seed_<seed>/plots/
        tier1_seed_<seed>/logs/               test_access.log
        prep_tier1/<key>/                     preprocessing cache, shared by all seeds
        tier1_multiseed/                      files that pool the seeds (AGG_DIR)

OUT_ROOT and RUN_SUFFIX are read from the environment. The defaults are ./fraud_baselines_out and
cli. For Google Drive, set OUT_ROOT to a folder that is mounted or synced on this machine.
Nothing else decides where files go, so moving a run to another machine only needs these variables.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

DEFAULT_OUT_ROOT, DEFAULT_SUFFIX = "./fraud_baselines_out", "cli"
# file name of each model inside tier1_seed_<seed>/models, and the file the model class saves
MODEL_FILES = {
    "lightgbm": ("lightgbm.txt", "model.txt"), "xgboost": ("xgboost.json", "model.json"),
    "catboost": ("catboost.cbm", "model.cbm"), "logreg_embed": ("logreg_embed.pt", "model.pt"),
    "mlp": ("mlp.pt", "model.pt"), "resnet_attn": ("resnet_attn.pt", "model.pt"),
}
CATBOOST_EXTRA = ("cat_cols.json", "catboost_cat_cols.json")   # (saved name, stored name)


def base_root(out_root: str | None = None) -> Path:
    return Path(out_root or os.environ.get("OUT_ROOT") or DEFAULT_OUT_ROOT)


def data_root() -> Path:
    """<project root>/datasets, whatever the current folder is."""
    return Path(__file__).resolve().parents[3] / "datasets"


def drive_root(out_root: str | None = None, run_suffix: str | None = None) -> Path:
    """The results folder is <name>_<suffix> next to OUT_ROOT."""
    base = base_root(out_root)
    suffix = run_suffix if run_suffix is not None else os.environ.get("RUN_SUFFIX", DEFAULT_SUFFIX)
    return base.with_name(f"{base.name}_{suffix}") if suffix else base


def mlflow_uri(out_root: str | None = None, run_suffix: str | None = None) -> str:
    root = drive_root(out_root, run_suffix).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{root / 'mlflow.db'}"


def mlflow_artifact_root(out_root: str | None = None, run_suffix: str | None = None) -> str:
    """MLflow artifacts also live in the results folder, so they follow OUT_ROOT."""
    root = drive_root(out_root, run_suffix).resolve() / "mlruns"
    root.mkdir(parents=True, exist_ok=True)
    return root.as_uri()


def seed_dir(seed: int, out_root: str | None = None, run_suffix: str | None = None) -> Path:
    d = drive_root(out_root, run_suffix) / f"tier1_seed_{seed}"
    for sub in ("models", "preds", "metrics", "plots", "logs"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def prep_dir(out_root: str | None = None, run_suffix: str | None = None) -> Path:
    """Cache of the fitted preprocessor and its arrays, shared by all seeds. Made on first use."""
    return drive_root(out_root, run_suffix) / "prep_tier1"


def hpo_dir(seed: int, out_root: str | None = None, run_suffix: str | None = None) -> Path:
    """Optuna study databases, trial tables and summaries of one seed."""
    d = seed_dir(seed, out_root, run_suffix) / "hpo"
    d.mkdir(parents=True, exist_ok=True)
    return d


def agg_dir(out_root: str | None = None, run_suffix: str | None = None) -> Path:
    d = drive_root(out_root, run_suffix) / "tier1_multiseed"
    d.mkdir(parents=True, exist_ok=True)
    return d


def preds_path(d: Path, name: str, split: str) -> Path:
    return d / "preds" / f"{name}_{split}.npy"


def frozen_path(d: Path, name: str) -> Path:
    return d / "metrics" / f"{name}_frozen.json"


def checkpoint_path(d: Path, name: str) -> Path:
    p = d / "models" / "checkpoints" / name
    p.mkdir(parents=True, exist_ok=True)
    return p / "last.pt"


def access_log_path(d: Path) -> Path:
    return d / "logs" / "test_access.log"


def store_model(saved_dir: Path, name: str, d: Path) -> None:
    """Move the files that model.save() wrote into the flat file name of the layout."""
    target, src_name = MODEL_FILES[name]
    shutil.copy2(saved_dir / src_name, d / "models" / target)
    if name == "catboost":
        shutil.copy2(saved_dir / CATBOOST_EXTRA[0], d / "models" / CATBOOST_EXTRA[1])


def load_model(model, name: str, d: Path) -> None:
    """Rebuild the folder that model.load() expects from the flat files, then load."""
    target, src_name = MODEL_FILES[name]
    path = d / "models" / target
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the dev stage of {name} first.")
    with tempfile.TemporaryDirectory() as t:
        shutil.copy2(path, Path(t) / src_name)
        if name == "catboost":
            shutil.copy2(d / "models" / CATBOOST_EXTRA[1], Path(t) / CATBOOST_EXTRA[0])
        model.load(Path(t))


def evaluate(y, p, thr: float) -> dict:
    """Threshold metrics of one model on one split."""
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "precision": precision, "recall": recall, "f1": f1, "threshold": thr,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def merge_rows(path: Path, new: pd.DataFrame, model: str) -> pd.DataFrame:
    """Write the rows of one model into a csv that holds all models. Old rows of it are replaced."""
    path = Path(path)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old["model"] != model], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new
