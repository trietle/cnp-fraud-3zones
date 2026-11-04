"""Tell run_seed.sh whether a stage is already finished for the current config.

Exit code 0 means done (skip it), 1 means run it. Nothing is trained or changed here.

    dev       frozen record with the same config hash, validation scores and the model file
    final     test scores and test metrics written after the frozen record
    analysis  rows of the model in zones.csv, recall_at_fpr.csv and xai_warn_metrics.csv
    tail      xai_metrics.csv has a row for every model in --models, and the calibration
              files of the seed exist

Example: uv run python scripts/stage_done.py --model lightgbm --seed 96 --stage dev
"""

import argparse
import json
import sys

import pandas as pd

from fraud_exp.experiments import layout
from fraud_exp.experiments.config import load_config
from fraud_exp.experiments.runner import cfg_hash

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["dev", "final", "analysis", "tail"])
ap.add_argument("--model", default=None)
ap.add_argument("--models", nargs="+", default=[])
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out-root", default=None, help="OUT_ROOT of the layout (env OUT_ROOT)")
ap.add_argument("--run-suffix", default=None, help="RUN_SUFFIX of the layout (env RUN_SUFFIX)")
a = ap.parse_args()


def has_rows(path, models) -> bool:
    if not path.exists():
        return False
    return set(models) <= set(pd.read_csv(path)["model"])


def check() -> tuple[bool, str]:
    d = layout.seed_dir(a.seed, a.out_root, a.run_suffix)
    metrics = d / "metrics"
    if a.stage == "tail":
        ok = has_rows(metrics / "xai_metrics.csv", a.models) and all(
            (metrics / f).exists()
            for f in ("calibration_crossfit.csv", "platt_fpr_comparison.csv"))
        return ok, "xai_metrics.csv or calibration files missing"
    name = a.model
    if name is None:
        raise SystemExit("--model is needed for this stage")
    if a.stage == "analysis":
        files = ("zones.csv", "recall_at_fpr.csv", "xai_warn_metrics.csv")
        return all(has_rows(metrics / f, [name]) for f in files), "rows of the model are missing"
    frozen = layout.frozen_path(d, name)
    if not frozen.exists():
        return False, "no frozen record"
    cfg = load_config([f"model={name}", f"seed={a.seed}", "experiment=zones"])
    if json.loads(frozen.read_text()).get("config_hash") != cfg_hash(cfg):
        return False, "the frozen record comes from another config"
    if a.stage == "dev":
        model_file = d / "models" / layout.MODEL_FILES[name][0]
        ok = layout.preds_path(d, name, "val").exists() and model_file.exists()
        return ok, "validation scores or model file missing"
    test_json = metrics / f"{name}_test.json"
    ok = (layout.preds_path(d, name, "test").exists() and test_json.exists()
          and test_json.stat().st_mtime >= frozen.stat().st_mtime)
    return ok, "no test result newer than the frozen record"


done, why = check()
label = a.model or "all models"
print(f"[stage_done] {a.stage} {label} seed {a.seed}: " + ("done" if done else f"to run ({why})"))
sys.exit(0 if done else 1)
