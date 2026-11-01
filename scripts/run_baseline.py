"""Run one baseline with Hydra-style overrides.

Example: uv run python scripts/run_baseline.py model=lightgbm seed=95 experiment=zones
"""

from __future__ import annotations

import json
import logging
import sys

from fraud_exp.data.loading import load_fingerprint, load_split_frame, resolve_data_root
from fraud_exp.experiments.config import load_config
from fraud_exp.experiments.runner import run_experiment

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def main() -> None:
    c = load_config(sys.argv[1:])
    d = c["data"]
    split_dir = resolve_data_root(d["data_root"]) / d["split_subdir"]
    fp = load_fingerprint(split_dir)
    train, val = load_split_frame(split_dir, "train"), load_split_frame(split_dir, "val")
    loader = (lambda: load_split_frame(split_dir, "test")) if c["stage"] == "final" else None
    out = run_experiment(c, train, val, loader, fp)
    print(json.dumps({"run_id": out["run_id"], **(out.get("test") or out["val"])}, indent=2))


if __name__ == "__main__":
    main()
