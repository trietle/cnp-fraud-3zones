"""WARN with a fixed score threshold t_warn versus the top K of each day.

The top K of each day always gives K alerts. A fixed t_warn is frozen on validation so that the
rows below t_block give about K alerts per day there. On test the number of alerts per day then
changes with the volume and the scores of that day. This script counts the alerts per day on test.
No model is trained and the threshold comes from validation only.
For each model and K it reports, as mean ± std over seeds:
    mean, min and max over days of (alerts per day / K)
    share of test days with more than K alerts, and the mean excess over K on those days
    recall of WARN with the fixed t_warn and with the top K (same t_block, same test rows)
The first and last test day can be partial, so the min is read with care.
Writes fixed_warn_threshold.csv (one row per seed, model and K) to
<OUT_ROOT>_<suffix>/tier1_multiseed/.

Example: uv run python scripts/fixed_warn_threshold.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd

from fraud_exp.evaluation.review_budget import threshold_at_budget, zone_masks
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.evaluation.thresholds import threshold_at_fpr
from fraud_exp.zones import BLOCK_FPR, K_GRID

ap = add_seed_args(argparse.ArgumentParser())
a = ap.parse_args()
ctx = load_context(a)
y_va, y_te = ctx["y_va"], ctx["y_te"]
day_va, day_te = ctx["day_va"], ctx["day_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]
days_te = np.unique(day_te)
order = [n for n in ["catboost", "lightgbm", "xgboost", "resnet_attn", "mlp", "logreg_embed"]
         if n in common]
pos = max(int(y_te.sum()), 1)

# Volume per day. A fixed threshold follows this volume, the top K does not.
print(f"validation: {len(y_va) / len(np.unique(day_va)):,.0f} rows per day over "
      f"{len(np.unique(day_va))} days | test: {len(y_te) / len(days_te):,.0f} rows per day "
      f"over {len(days_te)} days")

rows = []
for sd, v in preds_by_seed.items():
    for name in common:
        s_va, s_te = v["val"][name], v["test"][name]
        t_block = threshold_at_fpr(y_va, s_va, BLOCK_FPR)
        below = s_va < t_block                       # validation rows that BLOCK does not take
        block_te = s_te >= t_block
        for k in K_GRID:
            t_warn = threshold_at_budget(s_va[below], day_va[below], k)
            warn_fixed = (s_te >= t_warn) & ~block_te
            _, warn_topk, _ = zone_masks(s_te, day_te, k, t_block)
            n_day = np.array([warn_fixed[day_te == d].sum() for d in days_te])
            rows.append(dict(
                seed=sd, model=name, k=k, t_warn=t_warn,
                ratio_mean=n_day.mean() / k, ratio_min=n_day.min() / k,
                ratio_max=n_day.max() / k, days_over_k=float((n_day > k).mean()),
                excess_per_day=float(np.maximum(n_day - k, 0).mean()),
                recall_warn_fixed=float((warn_fixed & (y_te == 1)).sum() / pos),
                recall_warn_topk=float((warn_topk & (y_te == 1)).sum() / pos)))
res = pd.DataFrame(rows)
res.to_csv(agg / "fixed_warn_threshold.csv", index=False)


def ms(df, col):
    g = df.groupby("model")[col].agg(["mean", "std"]).reindex(order)
    return g["mean"].map("{:.3f}".format) + " ± " + g["std"].fillna(0).map("{:.3f}".format)


TABLES = [("ratio_mean", "Alerts per day / K, mean over days"),
          ("ratio_min", "Alerts per day / K, day with the fewest alerts"),
          ("ratio_max", "Alerts per day / K, day with the most alerts"),
          ("days_over_k", "Share of test days with more than K alerts"),
          ("excess_per_day", "Mean excess over K per day (alerts)"),
          ("recall_warn_fixed", "Recall of WARN with the fixed t_warn"),
          ("recall_warn_topk", "Recall of WARN with the top K of each day")]
print(f"\n{len(preds_by_seed)} seeds: {sorted(preds_by_seed)}")
for col, title in TABLES:
    print(f"\n{title} (mean ± std over seeds, test)")
    print(pd.DataFrame({f"K={k}": ms(res[res.k == k], col) for k in K_GRID}).to_string())
print(f"\nFiles in {agg}")
