"""BLOCK / WARN / ALLOW zones and recall at fixed FPR from the saved scores of one model and seed.

Needs the dev run (validation scores) and the final run (test scores) of the same config.
No model is trained and no threshold is chosen on test. Writes CSV files to
results/analysis/<run key>/.

Example: uv run python scripts/analyze_zones.py --model logreg_embed --seed 95
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_exp.data.loading import load_fingerprint, load_split_frame, resolve_data_root
from fraud_exp.evaluation.review_budget import zone_metrics
from fraud_exp.evaluation.thresholds import select_threshold
from fraud_exp.experiments.config import load_config
from fraud_exp.zones import BLOCK_FPR, FPR_TARGETS, K_GRID, find_frozen, load_scores

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="logreg_embed")
ap.add_argument("--variant", default="base")
ap.add_argument("--seed", type=int, default=95)
ap.add_argument("--results-dir", default="results")
a = ap.parse_args()

d = load_config([])["data"]
split_dir = resolve_data_root(d["data_root"]) / d["split_subdir"]
fp = load_fingerprint(split_dir)
val, test = load_split_frame(split_dir, "val"), load_split_frame(split_dir, "test")
y_va, y_te = val["isFraud"].to_numpy(), test["isFraud"].to_numpy()
day_te = (test["TransactionDT"].to_numpy() // 86400).astype(int)
amount = test["TransactionAmt"].to_numpy()

key = find_frozen(a.results_dir, a.model, a.variant, a.seed).stem
v, t = load_scores(a.results_dir, key, "val"), load_scores(a.results_dir, key, "test")
assert (v["TransactionID"].to_numpy() == val["TransactionID"].to_numpy()).all()
assert (t["TransactionID"].to_numpy() == test["TransactionID"].to_numpy()).all()
s_va, s_te = v["proba"].to_numpy(), t["proba"].to_numpy()

out = Path(a.results_dir, "analysis", key)
out.mkdir(parents=True, exist_ok=True)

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
recall_tab = pd.DataFrame(rows)
recall_tab.to_csv(out / "recall_at_fpr.csv", index=False)

# 2. BLOCK / WARN / ALLOW under a daily review budget K
zone_tab = pd.DataFrame([zone_metrics(y_te, s_te, day_te, k, thr[BLOCK_FPR], amount)
                         for k in K_GRID])
zone_tab.to_csv(out / "zones.csv", index=False)

print(f"split {fp.get('protocol')} | {key}")
print(f"test rows {len(y_te):,} | days {len(np.unique(day_te))}")
print(f"\nBLOCK threshold {thr[BLOCK_FPR]:.4f} (FPR {BLOCK_FPR:.1%} on validation)")
print("\nRecall at fixed FPR, test:")
print(recall_tab.round(4).to_string(index=False))
cols = ["k", "block_per_day", "warn_per_day", "recall_block", "recall_warn", "recall_cum",
        "precision_block", "precision_warn", "slip_rate", "allow_fraud_rate"]
print("\nZones per daily WARN budget k:")
print(zone_tab[cols].round(3).to_string(index=False))
print(f"\nFiles in {out}")
