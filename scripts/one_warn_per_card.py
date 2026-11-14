"""At most one WARN row per card and day.

BLOCK is the same for both rules: score >= t_block, chosen on validation at FPR alpha.
    top K per day   the K highest scores of each day among the rows BLOCK did not take (main rule)
    one per card    a card with a BLOCK row on a day is handled that day, so it has no WARN row on
                    that day. Every other card keeps only its highest-scoring row of the day, and
                    the K highest of these cards are WARN (review_budget.zone_masks_one_per_card).
A row without uid is its own card (a virtual single-use card), as in card_precision.py.
Reads the saved scores of every seed, no model is trained, t_block comes from validation only.
Reports mean ± std over seeds.
Writes one_warn_per_card.csv to <OUT_ROOT>_<suffix>/tier1_multiseed/.
Metrics: recall of BLOCK plus WARN on rows, recall on card-days (a fraudulent card-day is detected
when one of its rows is a BLOCK or WARN row), recall of the new-card group, precision of WARN,
WARN rows per day / K, and the share of WARN rows whose card has another WARN row or a BLOCK row
on the same day.

Example: uv run python scripts/one_warn_per_card.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd

from fraud_exp.evaluation.card_groups import GROUPS, assign_card_status, test_entities
from fraud_exp.evaluation.review_budget import zone_masks, zone_masks_one_per_card
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.evaluation.thresholds import threshold_at_fpr
from fraud_exp.zones import BLOCK_FPR, K_GRID

ap = add_seed_args(argparse.ArgumentParser())
a = ap.parse_args()
ctx = load_context(a)
y_va, y_te, day_te = ctx["y_va"], ctx["y_te"], ctx["day_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]
days_te = np.unique(day_te)
order = [n for n in ["catboost", "lightgbm", "xgboost", "resnet_attn", "mlp", "logreg_embed"]
         if n in common]

entity = test_entities(ctx["train"], ctx["val"], ctx["test"])
status = assign_card_status(ctx["train"], ctx["val"], ctx["test"], y_te)
new_fraud = np.isin(status, GROUPS["New card"]) & (y_te == 1)
card_day = pd.MultiIndex.from_arrays([day_te, entity]).factorize()[0]     # id of each card-day
n_cd = card_day.max() + 1
fraud_cd = np.bincount(card_day, weights=(y_te == 1)) > 0
print(f"test rows {len(y_te):,} | card-days {n_cd:,} | fraudulent card-days {int(fraud_cd.sum()):,}"
      f" | new-card frauds {int(new_fraud.sum())}")


def metrics(sd, name, k, rule, block, warn):
    alert = block | warn
    hit_cd = np.bincount(card_day, weights=(alert & (y_te == 1))) > 0
    rows_w = np.bincount(card_day[warn], minlength=n_cd)
    rows_b = np.bincount(card_day[block], minlength=n_cd)
    per_day = np.array([warn[day_te == d].sum() for d in days_te])
    return dict(
        seed=sd, model=name, k=k, rule=rule,
        recall=(alert & (y_te == 1)).sum() / max(int(y_te.sum()), 1),
        recall_warn=(warn & (y_te == 1)).sum() / max(int(y_te.sum()), 1),
        recall_card_day=(hit_cd & fraud_cd).sum() / max(int(fraud_cd.sum()), 1),
        recall_new_card=(alert & new_fraud).sum() / max(int(new_fraud.sum()), 1),
        precision_warn=float(y_te[warn].mean()) if warn.any() else np.nan,
        warn_ratio=per_day.mean() / k,
        share_card_has_other_warn=(float((rows_w[card_day[warn]] > 1).mean())
                                   if warn.any() else np.nan),
        share_card_blocked_same_day=(float((rows_b[card_day[warn]] > 0).mean())
                                     if warn.any() else np.nan))


rows = []
for sd, v in preds_by_seed.items():
    for name in common:
        s_te = v["test"][name]
        t_block = threshold_at_fpr(y_va, v["val"][name], BLOCK_FPR)
        for k in K_GRID:
            b, w, _ = zone_masks(s_te, day_te, k, t_block)
            rows.append(metrics(sd, name, k, "top K per day", b, w))
            b, w, _ = zone_masks_one_per_card(s_te, day_te, entity, k, t_block)
            rows.append(metrics(sd, name, k, "one WARN per card and day", b, w))
res = pd.DataFrame(rows)
res.to_csv(agg / "one_warn_per_card.csv", index=False)


def ms(df, col):
    g = df.groupby("model")[col].agg(["mean", "std"]).reindex(order)
    return g["mean"].map("{:.3f}".format) + " ± " + g["std"].fillna(0).map("{:.3f}".format)


TABLES = [("recall", "Recall of BLOCK plus WARN, rows"),
          ("recall_card_day", "Recall of BLOCK plus WARN, card-days"),
          ("recall_new_card", "Recall of BLOCK plus WARN, new-card group"),
          ("precision_warn", "Precision of WARN"),
          ("warn_ratio", "WARN rows per day / K"),
          ("share_card_has_other_warn", "Share of WARN rows with another WARN row of the card"),
          ("share_card_blocked_same_day", "Share of WARN rows whose card has a BLOCK row that day")]
print(f"\n{len(preds_by_seed)} seeds: {sorted(preds_by_seed)}")
for rule in res.rule.unique():
    sub = res[res.rule == rule]
    for col, title in TABLES:
        print(f"\n{rule} | {title} (mean ± std over seeds, test)")
        print(pd.DataFrame({f"K={k}": ms(sub[sub.k == k], col) for k in K_GRID}).to_string())
print(f"\nFiles in {agg}")
