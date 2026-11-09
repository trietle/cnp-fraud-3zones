"""Check that every model reads one complete preprocessing cache of the current split. Reads only.

For each model it loads the cache with the key of its config (dataset id, preprocessing settings,
PREP_VERSION, library versions). For each cache folder and each split (train, val, test) it checks
the rows and the row ids against the split, the columns against the fitted preprocessor and the
sha256 of the array against meta.json, as written by scripts/prepare_data.py. It stops at the first
problem. The Colab notebooks run it before any training.

Example: uv run python scripts/check_cache.py
         FRAUD_DATASET=sparkov uv run python scripts/check_cache.py
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from fraud_exp.data.loading import ID_COL, load_fingerprint, resolve_data_root
from fraud_exp.data.prep_cache import SPLITS, _file_hash, _ids_hash
from fraud_exp.experiments.config import load_config
from fraud_exp.experiments.runner import fit_preprocessor

MODELS = ["logreg_embed", "lightgbm", "xgboost", "catboost", "mlp", "resnet_attn"]

cfg0 = load_config([])
split_dir = resolve_data_root(cfg0["data"]["data_root"]) / cfg0["data"]["split_subdir"]
fp = load_fingerprint(split_dir)
ids = {s: _ids_hash(pd.read_parquet(split_dir / f"{s}.parquet", columns=[ID_COL])[ID_COL]
                    .to_numpy()) for s in SPLITS}
print(f"split {split_dir} | dataset id {fp['id']}")
checked = {}
for m in MODELS:
    cfg = load_config([f"model={m}"])
    cfg["_dataset_id"] = fp["id"]
    pre = fit_preprocessor(cfg, None)   # raises FileNotFoundError when the key differs
    folder = pre._dir
    if folder not in checked:
        meta = json.loads((folder / "meta.json").read_text())
        for s in SPLITS:
            e, path = meta["splits"].get(s, {}), folder / f"X_{s}.npy"
            want = {"rows": fp["splits"][s]["rows"], "ids": ids[s],
                    "cols": len(pre.feature_names)}
            problem = ("not in meta.json" if not e else
                       "file missing" if not path.exists() else
                       "rows, ids or columns differ" if {k: e.get(k) for k in want} != want else
                       "file hash differs" if _file_hash(path) != e.get("sha256") else None)
            if problem:
                sys.exit(f"[ERROR] {folder.name}/X_{s}.npy: {problem}. "
                         "Run scripts/prepare_data.py and upload the prep folder again.")
        checked[folder] = {s: meta["splits"][s]["sha256"] for s in SPLITS}
        print(f"[OK] {folder.name}: key {meta['key']} | {len(pre.feature_names)} columns | "
              + " ".join(f"{s} {h}" for s, h in checked[folder].items()))
    print(f"[OK] {m} uses {folder.name}")
print(f"[OK] {len(MODELS)} models read {len(checked)} cache folders, each complete and unchanged")
