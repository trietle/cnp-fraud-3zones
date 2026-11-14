"""Segment-specific t_warn inside the WARN zone.

BLOCK is the same for every rule: score >= t_block, chosen on validation at FPR alpha. WARN is the
rest. Three WARN rules are compared at the same budget of K alerts per day on validation:
    top K          the K highest scores of each day among the rows BLOCK did not take (main rule)
    global t_warn  one score threshold for all rows, frozen on validation
    segmented      one score threshold for rows with a uid and one for rows without a uid, both
                   frozen on validation. A common FPR is searched so that the two thresholds give
                   K WARN alerts per day on validation (segmented_at_budget).
A row has no uid when card1, addr1 or D1 is missing. The groups use no label.
Reads the saved scores of every seed, no model is trained, thresholds come from validation only.
Reports mean ± std over seeds. Writes segmented_warn.csv to <OUT_ROOT>_<suffix>/tier1_multiseed/.
On a dataset where every row has a uid (Sparkov) the segmented rule equals the global rule.

Example: uv run python scripts/segmented_warn.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd

from fraud_exp.evaluation.review_budget import (
    apply_segmented,
    segmented_at_budget,
    threshold_at_budget,
    zone_masks,
)
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.evaluation.thresholds import threshold_at_fpr
from fraud_exp.zones import BLOCK_FPR, K_GRID

UID_PARTS = ["card1", "addr1", "D1"]

ap = add_seed_args(argparse.ArgumentParser())
a = ap.parse_args()
ctx = load_context(a)
y_va, y_te, val, test = ctx["y_va"], ctx["y_te"], ctx["val"], ctx["test"]
day_va, day_te = ctx["day_va"], ctx["day_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]
days_te = np.unique(day_te)
order = [n for n in ["catboost", "lightgbm", "xgboost", "resnet_attn", "mlp", "logreg_embed"]
         if n in common]

grp_va = np.where(val[UID_PARTS].notna().all(axis=1).to_numpy(), "uid", "no_uid")
grp_te = np.where(test[UID_PARTS].notna().all(axis=1).to_numpy(), "uid", "no_uid")
no_te = grp_te == "no_uid"
print(f"rows without uid: validation {np.mean(grp_va == 'no_uid'):.1%}, test {no_te.mean():.1%}")
pos, pos_no = max(int(y_te.sum()), 1), max(int(((y_te == 1) & no_te).sum()), 1)
pos_uid = max(int(((y_te == 1) & ~no_te).sum()), 1)
neg_no = max(int(((y_te == 0) & no_te).sum()), 1)
neg_uid = max(int(((y_te == 0) & ~no_te).sum()), 1)


def row(sd, name, k, rule, block, warn):
    alert = block | warn
    per_day = np.array([warn[day_te == d].sum() for d in days_te])
    return dict(
        seed=sd, model=name, k=k, rule=rule,
        warn_ratio=per_day.mean() / k, days_over_k=float((per_day > k).mean()),
        recall=(alert & (y_te == 1)).sum() / pos,
        recall_no_uid=(alert & no_te & (y_te == 1)).sum() / pos_no,
        recall_uid=(alert & ~no_te & (y_te == 1)).sum() / pos_uid,
        fpr_no_uid=(alert & no_te & (y_te == 0)).sum() / neg_no,
        fpr_uid=(alert & ~no_te & (y_te == 0)).sum() / neg_uid,
        queue_share_no_uid=(warn & no_te).sum() / max(int(warn.sum()), 1))


rows = []
for sd, v in preds_by_seed.items():
    for name in common:
        s_va, s_te = v["val"][name], v["test"][name]
        t_block = threshold_at_fpr(y_va, s_va, BLOCK_FPR)
        block_te = s_te >= t_block
        below = s_va < t_block                       # validation rows that BLOCK does not take
        for k in K_GRID:
            _, warn_topk, _ = zone_masks(s_te, day_te, k, t_block)
            t_glob = threshold_at_budget(s_va[below], day_va[below], k)
            warn_glob = (s_te >= t_glob) & ~block_te
            t_seg = segmented_at_budget(y_va[below], s_va[below], grp_va[below], day_va[below],
                                        k, threshold_at_fpr)
            warn_seg = apply_segmented(s_te, grp_te, t_seg) & ~block_te
            rows.append(row(sd, name, k, "top K per day", block_te, warn_topk))
            rows.append(row(sd, name, k, "global t_warn", block_te, warn_glob))
            rows.append(row(sd, name, k, "segmented t_warn", block_te, warn_seg))
res = pd.DataFrame(rows)
res.to_csv(agg / "segmented_warn.csv", index=False)


def ms(df, col):
    g = df.groupby("model")[col].agg(["mean", "std"]).reindex(order)
    return g["mean"].map("{:.3f}".format) + " ± " + g["std"].fillna(0).map("{:.3f}".format)


TABLES = [("recall", "Recall of BLOCK plus WARN"),
          ("recall_no_uid", "Recall, rows without uid"),
          ("fpr_no_uid", "FPR of BLOCK plus WARN, rows without uid"),
          ("fpr_uid", "FPR of BLOCK plus WARN, rows with a uid"),
          ("queue_share_no_uid", "Share of WARN alerts on rows without uid"),
          ("warn_ratio", "WARN alerts per day / K"),
          ("days_over_k", "Share of test days with more than K WARN alerts")]
print(f"\n{len(preds_by_seed)} seeds: {sorted(preds_by_seed)}")
for rule in res.rule.unique():
    sub = res[res.rule == rule]
    for col, title in TABLES:
        print(f"\n{rule} | {title} (mean ± std over seeds, test)")
        print(pd.DataFrame({f"K={k}": ms(sub[sub.k == k], col) for k in K_GRID}).to_string())
print(f"\nFiles in {agg}")
