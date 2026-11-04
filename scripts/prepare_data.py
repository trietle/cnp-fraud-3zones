"""Build the temporal split from the raw IEEE-CIS CSVs. Raw files are only read."""

from __future__ import annotations

import argparse
import json

from fraud_exp.data.loading import prepare_splits, resolve_data_root
from fraud_exp.experiments.config import load_config


def main() -> None:
    d = load_config([])["data"]   # the defaults follow FRAUD_DATASET
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--raw-subdir", default=d["raw_subdir"])
    ap.add_argument("--split-subdir", default=d["split_subdir"])
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--gap-days", type=float, default=0.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    root = resolve_data_root(a.data_root)
    fp = prepare_splits(root / a.raw_subdir, root / a.split_subdir, a.train_frac, a.val_frac,
                        a.gap_days, a.force)
    print(json.dumps(fp, indent=2))


if __name__ == "__main__":
    main()
