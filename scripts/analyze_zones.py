"""BLOCK / WARN / ALLOW zones and recall at fixed FPR from the saved scores of one model and seed.

Needs the dev run (validation scores) and the final run (test scores) of the same config.
No model is trained and no threshold is chosen on test. Writes CSV files to
<OUT_ROOT>_<suffix>/tier1_seed_<seed>/metrics/.

Example: uv run python scripts/analyze_zones.py --model logreg_embed --seed 95
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_exp.data.loading import load_fingerprint, load_split_frame, resolve_data_root
from fraud_exp.evaluation.review_budget import zone_metrics
from fraud_exp.evaluation.thresholds import select_threshold
from fraud_exp.experiments.config import load_config
from fraud_exp.experiments.layout import merge_rows, seed_dir
from fraud_exp.zones import BLOCK_FPR, FPR_TARGETS, K_GRID, load_scores

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="logreg_embed")
ap.add_argument("--seed", type=int, default=95)
ap.add_argument("--out-root", default=None, help="OUT_ROOT of the layout (env OUT_ROOT)")
ap.add_argument("--run-suffix", default=None, help="RUN_SUFFIX of the layout (env RUN_SUFFIX)")
a = ap.parse_args()

d = load_config([])["data"]
split_dir = resolve_data_root(d["data_root"]) / d["split_subdir"]
fp = load_fingerprint(split_dir)
val, test = load_split_frame(split_dir, "val"), load_split_frame(split_dir, "test")
y_va, y_te = val["isFraud"].to_numpy(), test["isFraud"].to_numpy()
day_te = (test["TransactionDT"].to_numpy() // 86400).astype(int)
amount = test["TransactionAmt"].to_numpy()

d_out = seed_dir(a.seed, a.out_root, a.run_suffix)
out = d_out / "metrics"
s_va = load_scores(d_out, a.model, "val", len(val))
s_te = load_scores(d_out, a.model, "test", len(test))

# Thresholds come from validation only
thr = {f: select_threshold(y_va, s_va, "recall_at_fpr", f)["threshold"] for f in FPR_TARGETS}

# 1. Recall at fixed FPR
rows = []
for f in FPR_TARGETS:
    hit = s_te >= thr[f]
    rows.append(dict(target_fpr=f, threshold=thr[f],
                     recall=(hit & (y_te == 1)).sum() / (y_te == 1).sum(),
                     fpr=(hit & (y_te == 0)).sum() / (y_te == 0).sum(),
                     test_pr_auc=average_precision_score(y_te, s_te)))
recall_tab = pd.DataFrame(rows).assign(model=a.model)
recall_tab = recall_tab[["model", *[c for c in recall_tab if c != "model"]]]
merge_rows(out / "recall_at_fpr.csv", recall_tab, a.model)

# 2. BLOCK / WARN / ALLOW under a daily review budget K
zone_tab = pd.DataFrame(
    [dict(model=a.model, **zone_metrics(y_te, s_te, day_te, k, thr[BLOCK_FPR], amount))
     for k in K_GRID])
merge_rows(out / "zones.csv", zone_tab, a.model)

print(f"split {fp.get('protocol')} | {a.model} | seed {a.seed}")
print(f"test rows {len(y_te):,} | days {len(np.unique(day_te))}")
print(f"\nBLOCK threshold {thr[BLOCK_FPR]:.4f} (FPR {BLOCK_FPR:.1%} on validation)")
print("\nRecall at fixed FPR, test:")
print(recall_tab.round(4).to_string(index=False))
cols = ["k", "block_per_day", "warn_per_day", "recall_block", "recall_warn", "recall_cum",
        "precision_block", "precision_warn", "slip_rate", "allow_fraud_rate"]
print("\nZones per daily WARN budget k:")
print(zone_tab[cols].round(3).to_string(index=False))
print(f"\nFiles in {out}")
