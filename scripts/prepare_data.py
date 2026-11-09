"""Prepare a dataset once: build the temporal split, then the preprocessing cache.

1. The split (train, val, test parquet and fingerprint.json) is built from the raw files. Raw files
   are only read. An existing split is kept unless --force is given.
2. The preprocessing cache of train, validation and test is built for the six models in
   <split folder>/prep/. The test array holds features only, fitted on train. Test labels and
   scores are read only after the test gate opens. A valid array is kept, a missing or stale one
   is built again. meta.json keeps its shape and sha256.

Run it once on the laptop and copy the folder <dataset>/processed/ to Drive. Delete the old prep
folder on Drive first, because an upload does not remove old files. Training then reads the split
and the cache, checks the hash and does no preprocessing.

    uv run python scripts/prepare_data.py
    FRAUD_DATASET=sparkov uv run python scripts/prepare_data.py
"""

from __future__ import annotations

import argparse
import json

from fraud_exp.data.loading import (
    load_fingerprint,
    load_split_frame,
    prepare_splits,
    resolve_data_root,
)
from fraud_exp.experiments.config import load_config
from fraud_exp.experiments.runner import fit_preprocessor

MODELS = ["logreg_embed", "lightgbm", "xgboost", "catboost", "mlp", "resnet_attn"]


def main() -> None:
    d = load_config([])["data"]   # the defaults follow FRAUD_DATASET
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--raw-subdir", default=d["raw_subdir"])
    ap.add_argument("--split-subdir", default=d["split_subdir"])
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--gap-days", type=float, default=0.0)
    ap.add_argument("--force", action="store_true", help="build the split again")
    a = ap.parse_args()
    root = resolve_data_root(a.data_root)
    split_dir = root / a.split_subdir

    if (split_dir / "test.parquet").exists() and not a.force:
        fp = load_fingerprint(split_dir)
        print(f"[OK] Split exists in {split_dir}, kept. Use --force to build it again.")
    else:
        fp = prepare_splits(root / a.raw_subdir, split_dir, a.train_frac, a.val_frac,
                            a.gap_days, a.force)
    print(json.dumps(fp, indent=2))

    train, val, test = (load_split_frame(split_dir, s) for s in ("train", "val", "test"))
    for m in MODELS:
        cfg = load_config([f"model={m}"])
        cfg["data"] = {**cfg["data"], "data_root": str(root), "split_subdir": a.split_subdir}
        pre = fit_preprocessor({**cfg, "_dataset_id": fp["id"]}, train, build=True)
        for name, frame in (("train", train), ("val", val), ("test", test)):
            pre.transform(frame, name)
        print(f"[OK] preprocessing cache for {m}")
    print(f"[OK] Cache in {split_dir / 'prep'}")


if __name__ == "__main__":
    main()
