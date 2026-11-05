"""Run or resume an Optuna study using train and validation data only.

Example: uv run python scripts/run_hpo.py model=lightgbm seed=95 hpo.n_trials=20
Overrides starting with `hpo.` change the search budget. Others are Hydra overrides.
"""

from __future__ import annotations

import json
import logging
import sys

from omegaconf import OmegaConf

from fraud_exp.data.loading import load_fingerprint, load_split_frame, resolve_data_root
from fraud_exp.experiments.config import CONFIG_DIR, load_config
from fraud_exp.experiments.hpo import override_string, run_hpo

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")


def main() -> None:
    args = sys.argv[1:]
    hpo_over = [a[4:] for a in args if a.startswith("hpo.")]
    cfg = load_config([a for a in args if not a.startswith("hpo.")])
    hpo_cfg = OmegaConf.load(CONFIG_DIR / "hpo" / f"{cfg['model']['name']}.yaml")
    hpo = OmegaConf.to_container(OmegaConf.merge(hpo_cfg, OmegaConf.from_dotlist(hpo_over)))
    d = cfg["data"]
    split_dir = resolve_data_root(d["data_root"]) / d["split_subdir"]
    cfg["_dataset_id"] = load_fingerprint(split_dir).get("id", "unknown")   # key of the prep cache
    train, val = load_split_frame(split_dir, "train"), load_split_frame(split_dir, "val")
    summary = run_hpo(cfg, hpo, train, val)
    print(json.dumps(summary, indent=2))
    tuned = f"{summary['study']}_tuned.yaml"
    print(f"\nParameters as a config file: {tuned} in the hpo folder. For a dataset other than "
          f"IEEE-CIS copy it to configs/tuned/<dataset>/{cfg['model']['name']}.yaml")
    print("\nReproduce the best config with:\n  uv run python scripts/run_baseline.py "
          f"model={cfg['model']['name']} {override_string(summary)}")


if __name__ == "__main__":
    main()
