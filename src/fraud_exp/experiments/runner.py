"""Experiment lifecycle shared by every model.

Stages:
  dev    fit on train, early stop on val, pick threshold on val, freeze it. No test access.
  final  needs final_eval=true and the frozen record. Loads the saved model, scores test once.

All files go to the layout of experiments/layout.py (tier1_seed_<seed>/{models,preds,metrics,logs}).
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import mlflow
import numpy as np

from fraud_exp.data import prep_cache
from fraud_exp.data.loading import resolve_data_root
from fraud_exp.data.preprocessing import Preprocessor
from fraud_exp.evaluation.metrics import evaluate
from fraud_exp.evaluation.thresholds import freeze, select_threshold
from fraud_exp.experiments import layout, tracking
from fraud_exp.experiments.gate import TestGate
from fraud_exp.models.base import build_model
from fraud_exp.seeding import seed_everything

log = logging.getLogger(__name__)
NON_IDENTITY_KEYS = ("stage", "final_eval", "resume", "_dataset_id", "out_root", "run_suffix",
                     "tracking_uri", "artifact_root", "prep_cache", "force_preprocess")


def cfg_hash(cfg: dict) -> str:
    return tracking.config_hash({k: v for k, v in cfg.items() if k not in NON_IDENTITY_KEYS})


def tags_dataset_id(cfg: dict) -> str:
    return str(cfg.get("_dataset_id", "unknown"))


def latency_ms_per_1k(model, X, repeats: int = 3) -> float:
    n = min(len(X), 1000)
    sample = X.iloc[:n]
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(sample)
        best = min(best, time.perf_counter() - t0)
    return best * 1000 * 1000 / n


def make_preprocessor(cfg: dict) -> Preprocessor:
    pc = cfg["model"].get("preprocess", {})
    return Preprocessor(use_time=cfg.get("features", {}).get("use_time", False),
                        d_gaps=cfg.get("features", {}).get("d_gaps", True),
                        standardize=pc.get("standardize", False),
                        encoding=pc.get("encoding", "frequency"),
                        impute=pc.get("impute", True), min_count=pc.get("min_count", 1),
                        missing_indicator=pc.get("missing_indicator", False),
                        numeric_transform=pc.get("numeric_transform", "standard"),
                        log1p_cols=list(pc.get("log1p_cols", [])),
                        prep_seed=int(cfg.get("prep_seed", 95)),
                        drop_regex=list(cfg.get("features", {}).get("drop_regex", [])))


def fit_preprocessor(cfg: dict, train_frame, build: bool = False):
    """Fitted preprocessor. It is read from the cache <split folder>/prep when the settings match.

    The cache is off when prep_cache is false or when the dataset id is unknown.
    force_preprocess=true deletes the cache entry of this key and builds it again.
    """
    d = cfg["data"]
    root = (resolve_data_root(d["data_root"]) / d["split_subdir"] / "prep"
            if cfg.get("prep_cache", True) else None)
    return prep_cache.prepare(make_preprocessor(cfg), train_frame, root,
                              str(cfg.get("_dataset_id", "unknown")),
                              bool(cfg.get("force_preprocess", False)), build)


def run_experiment(
    cfg: dict,
    train_frame,
    val_frame,
    test_frame_loader: Callable[[], object] | None = None,
    fingerprint: dict | None = None,
) -> dict:
    """Run one experiment. test_frame_loader is only called after the gate opens."""
    seed = cfg["seed"]
    cfg = {**cfg, "_dataset_id": (fingerprint or {}).get("id", "unknown")}
    seed_everything(seed, cfg.get("deterministic", True))
    mname = cfg["model"]["name"]
    d = layout.seed_dir(seed, cfg.get("out_root"), cfg.get("run_suffix"))
    frozen = layout.frozen_path(d, mname)
    stage = cfg["stage"]
    tags = {"stage": stage, "model": cfg["model"]["name"], "variant": cfg["variant"],
            "seed": seed, "config_hash": cfg_hash(cfg),
            "dataset_id": (fingerprint or {}).get("id", "unknown"),
            "split_protocol": (fingerprint or {}).get("protocol", "unknown")}
    name = tracking.run_name(stage, cfg["model"]["name"], cfg["variant"], seed)
    with tmp_artifacts() as tmp, tracking.start_run(
        cfg.get("tracking_uri") or layout.mlflow_uri(cfg.get("out_root"), cfg.get("run_suffix")),
        cfg["experiment"], name, tags,
        artifact_root=(cfg.get("artifact_root")
                       or layout.mlflow_artifact_root(cfg.get("out_root"), cfg.get("run_suffix"))),
    ) as run:
        tracking.log_params({"seed": seed, "model": cfg["model"], "threshold": cfg["threshold"],
                             "features": cfg.get("features", {})})
        (tmp / "resolved_config.json").write_text(json.dumps(cfg, indent=2, default=str))
        mlflow.log_artifact(str(tmp / "resolved_config.json"))
        mlflow.log_dict(tracking.env_info(), "environment.json")
        if fingerprint:
            mlflow.log_dict(fingerprint, "dataset_fingerprint.json")

        pre = fit_preprocessor(cfg, train_frame)
        model = build_model(cfg["model"], seed)
        if stage == "dev":
            out = _dev(cfg, model, pre, train_frame, val_frame, d, frozen, run)
        elif stage == "final":
            out = _final(cfg, model, pre, test_frame_loader, d, frozen, run)
        else:
            raise ValueError(f"unknown stage {stage}")
        out["run_id"] = run.info.run_id
        return out


class tmp_artifacts:
    def __enter__(self) -> Path:
        self._d = tempfile.TemporaryDirectory()
        return Path(self._d.name)

    def __exit__(self, *a):
        self._d.cleanup()


def _dev(cfg, model, pre, train_frame, val_frame, d, frozen, run) -> dict:
    name = cfg["model"]["name"]
    train, val = pre.transform(train_frame, "train"), pre.transform(val_frame, "val")
    if cfg.get("checkpointing", True) and hasattr(model, "set_checkpoint"):
        model.set_checkpoint(layout.checkpoint_path(d, name), cfg.get("resume", True),
                             {"config_hash": cfg_hash(cfg), "seed": cfg["seed"],
                              "dataset_id": tags_dataset_id(cfg)})
    fit = model.fit(train, val, cfg)
    resumed = fit.extra.get("resumed_from_epoch")
    if resumed is not None:
        mlflow.set_tag("resumed_from_epoch", resumed)
    p_val = model.predict_proba(val.X)
    th = cfg["threshold"]
    sel = select_threshold(val.y, p_val, th["strategy"], th.get("value"))
    metrics = evaluate(val.y, p_val, sel["threshold"])
    tracking.log_metrics(metrics, prefix="val_")
    tracking.log_metrics({"train_seconds": fit.train_seconds,
                          "n_params": fit.n_params or 0,
                          "best_iteration": fit.best_iteration or 0,
                          "inference_ms_per_1k": latency_ms_per_1k(model, val.X)})
    for metric, values in fit.history.items():
        for step, v in enumerate(values):
            mlflow.log_metric(f"curve_{metric}", v, step=step)
    mlflow.set_tag("device", fit.device)
    mlflow.set_tag("latency_device", model.inference_device)
    mlflow.log_dict(sel, "threshold_report.json")
    scores = layout.preds_path(d, name, "val")
    np.save(scores, p_val)
    mlflow.log_artifact(str(scores), "predictions")
    with tempfile.TemporaryDirectory() as t:
        model.save(Path(t))
        layout.store_model(Path(t), name, d)
        mlflow.log_artifacts(t, "model")
    notebook_metrics = layout.evaluate(val.y, p_val, sel["threshold"])
    notebook_metrics.update(train_sec=round(float(fit.train_seconds), 1),
                            best_iter=fit.best_iteration)
    (d / "metrics" / f"{name}.json").write_text(json.dumps(notebook_metrics, indent=2,
                                                           default=float))
    freeze(sel, frozen, {"config_hash": cfg_hash(cfg), "run_id": run.info.run_id,
                         "seed": cfg["seed"]})
    mlflow.log_artifact(str(frozen), "frozen")
    log.info("dev val AP=%.4f threshold=%.4f", metrics["average_precision"], sel["threshold"])
    return {"val": metrics, "threshold": sel, "fit": fit, "frozen_path": frozen}


def _final(cfg, model, pre, loader, d, frozen, run) -> dict:
    name = cfg["model"]["name"]
    gate = TestGate(frozen, cfg.get("final_eval", False), layout.access_log_path(d))
    record = gate.open(f"{name}_s{cfg['seed']}")
    if record.get("config_hash") != cfg_hash(cfg):
        raise ValueError(f"The frozen record of {name} comes from another config. "
                         "Run the dev stage again with the current config.")
    if loader is None:
        raise ValueError("final stage needs a test loader")
    layout.load_model(model, name, d)
    test = pre.transform(loader(), "test")
    p = model.predict_proba(test.X)
    metrics = evaluate(test.y, p, record["threshold"])
    tracking.log_metrics(metrics, prefix="test_")
    mlflow.set_tag("frozen_from_run", record["run_id"])
    scores = layout.preds_path(d, name, "test")
    np.save(scores, p)
    mlflow.log_artifact(str(scores), "predictions")
    (d / "metrics" / f"{name}_test.json").write_text(
        json.dumps(layout.evaluate(test.y, p, record["threshold"]), indent=2, default=float))
    mlflow.set_tag("latency_device", model.inference_device)
    mlflow.log_metrics({"inference_ms_per_1k_test": latency_ms_per_1k(model, test.X)})
    return {"test": metrics, "threshold": record}
