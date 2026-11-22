"""Daily number of BLOCK decisions |B_d|: its distribution over test days, not only its mean.

The share of reviews saved by the three zones is sum_d |B_d| / sum_d (|B_d| + |W_d|), so it depends
on the scores only through |B_d|. |B_d| does not depend on the review capacity K.
Reads the saved scores of every seed. No model is trained. The BLOCK threshold comes from
validation only (target FPR BLOCK_FPR).

The summary uses full days only. The day at the split boundary also holds validation rows, so its
test part covers only some hours (IEEE-CIS day 161, Sparkov day 681). It is kept in the per-day
file and flagged by full_day = False. The summary also reports |B_d| per 1000 test transactions of
the day, which makes days and datasets of different volume comparable.

Writes to <OUT_ROOT>_<suffix>/tier1_multiseed/:
    block_per_day.csv          one row per seed, model and test day
    block_per_day_summary.csv  per seed, model and count: mean, std, median, P90 and max
                               over full days

Example: OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 \
    uv run python scripts/block_per_day.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd

from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.evaluation.thresholds import threshold_at_fpr
from fraud_exp.zones import BLOCK_FPR

STATS = ["mean", "std", "q50", "q90", "max"]
ORDER = ["catboost", "lightgbm", "xgboost", "resnet_attn", "mlp", "logreg_embed"]

ap = add_seed_args(argparse.ArgumentParser())
a = ap.parse_args()
ctx = load_context(a)
y_va, y_te, day_va, day_te = ctx["y_va"], ctx["y_te"], ctx["day_va"], ctx["day_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]
order = [n for n in ORDER if n in common]

days, codes = np.unique(day_te, return_inverse=True)
rows_day = np.bincount(codes)
fraud_day = np.bincount(codes, weights=y_te).astype(int)
full_day = ~np.isin(days, np.unique(day_va))
print(f"test: {len(days)} days, {full_day.sum()} full | partial (shared with validation): "
      f"{days[~full_day].tolist()} with {rows_day[~full_day].tolist()} rows | rows per full day: "
      f"min {rows_day[full_day].min()}, max {rows_day[full_day].max()} | fraud per full day: "
      f"mean {fraud_day[full_day].mean():.1f}")

rows = []
for sd, v in preds_by_seed.items():
    for name in common:
        t_block = threshold_at_fpr(y_va, v["val"][name], BLOCK_FPR)
        block = v["test"][name] >= t_block
        n_block = np.bincount(codes, weights=block, minlength=len(days)).astype(int)
        n_false = np.bincount(codes, weights=block & (y_te == 0), minlength=len(days)).astype(int)
        rows.append(pd.DataFrame({"seed": sd, "model": name, "day": days, "full_day": full_day,
                                  "rows": rows_day, "fraud": fraud_day, "block": n_block,
                                  "block_false": n_false, "block_true": n_block - n_false}))
per_day = pd.concat(rows, ignore_index=True)
per_day["block_per_1k"] = 1000 * per_day["block"] / per_day["rows"]
per_day["block_false_per_1k"] = 1000 * per_day["block_false"] / per_day["rows"]
per_day.to_csv(agg / "block_per_day.csv", index=False)


def describe(x: pd.Series) -> pd.Series:
    return pd.Series({"n_days": len(x), "mean": x.mean(), "std": x.std(ddof=1),
                      "q50": x.quantile(0.5), "q90": x.quantile(0.9), "max": x.max(),
                      "day_max": int(per_day.loc[x.idxmax(), "day"])})


full = per_day[per_day["full_day"]]
summ = []
for col in ("block", "block_false", "block_true", "block_per_1k", "block_false_per_1k"):
    s = full.groupby(["seed", "model"])[col].apply(describe).unstack().reset_index()
    s.insert(2, "count", col)
    summ.append(s)
summary = pd.concat(summ, ignore_index=True)
summary.to_csv(agg / "block_per_day_summary.csv", index=False)

# Mean +- std over seeds of each statistic, for the console
for col in ("block", "block_false", "block_per_1k"):
    s = summary[summary["count"] == col].groupby("model")[STATS]
    tab = (s.mean().round(1).astype(str) + " ± " + s.std().round(1).astype(str)).reindex(order)
    print(f"\n{col} per full test day (BLOCK FPR target {BLOCK_FPR:g}), mean ± std over seeds")
    print(tab.to_string())
