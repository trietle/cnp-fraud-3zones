"""Model selection on validation: by PR AUC versus by recall of new cards at K.

For each seed and each daily budget K, two models are chosen on VALIDATION only:
    by PR AUC          the highest validation PR AUC
    by recall at K     the highest validation recall of the "new uid" group in the top K per day
The test set is then used only to report the recall of the new-uid group at K of the two choices.
The 95% CI of the difference resamples test days. Both bounds are averaged over seeds, as in
review_budget_seeds.py. Writes model_selection.csv to <OUT_ROOT>_<suffix>/tier1_multiseed/.

Example: uv run python scripts/model_selection.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_exp.evaluation.card_groups import GROUPS, assign_card_status, assign_card_status_val
from fraud_exp.evaluation.review_budget import daily_topk_mask
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.zones import K_GRID

ap = add_seed_args(argparse.ArgumentParser())
a = ap.parse_args()
ctx = load_context(a)
y_va, y_te, day_va, day_te = ctx["y_va"], ctx["y_te"], ctx["day_va"], ctx["day_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]

new = GROUPS["New card"]
new_va = np.isin(assign_card_status_val(ctx["train"], ctx["val"], y_va), new) & (y_va == 1)
status_te = assign_card_status(ctx["train"], ctx["val"], ctx["test"], y_te)
new_te = np.isin(status_te, new) & (y_te == 1)
print(f"new-card frauds: validation {int(new_va.sum())}, test {int(new_te.sum())}")

days = np.unique(day_te)
day_idx = [np.flatnonzero(day_te == d) for d in days]
draws = np.random.default_rng(a.boot_seed).integers(0, len(days), size=(a.n_boot, len(days)))
pos_day = np.array([new_te[ix].sum() for ix in day_idx])
n_pos = pos_day[draws].sum(1)
assert n_pos.min() > 0, "a resample has no new-card fraud"


def tp_per_day(score, k):
    hit = daily_topk_mask(score, day_te, k) & new_te
    return np.array([hit[ix].sum() for ix in day_idx])


rows = []
for k in K_GRID:
    for sd, v in preds_by_seed.items():
        pr = {m: average_precision_score(y_va, v["val"][m]) for m in common}
        rec = {m: (daily_topk_mask(v["val"][m], day_va, k) & new_va).sum() / new_va.sum()
               for m in common}
        m_pr, m_rec = max(pr, key=pr.get), max(rec, key=rec.get)
        tp_pr, tp_rec = tp_per_day(v["test"][m_pr], k), tp_per_day(v["test"][m_rec], k)
        d = (tp_rec[draws].sum(1) - tp_pr[draws].sum(1)) / n_pos
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(k=k, seed=sd, by_pr_auc=m_pr, by_recall_at_k=m_rec,
                         test_recall_by_pr_auc=tp_pr.sum() / pos_day.sum(),
                         test_recall_by_recall_at_k=tp_rec.sum() / pos_day.sum(),
                         diff=(tp_rec.sum() - tp_pr.sum()) / pos_day.sum(),
                         ci_low=lo, ci_high=hi))
out = pd.DataFrame(rows)
out.to_csv(agg / "model_selection.csv", index=False)

g = out.groupby("k")
summary = pd.DataFrame({
    "by PR AUC": g["test_recall_by_pr_auc"].mean().map("{:.3f}".format),
    "by recall at K": g["test_recall_by_recall_at_k"].mean().map("{:.3f}".format),
    "diff mean ± std": g["diff"].mean().map("{:+.3f}".format) + " ± "
    + g["diff"].std().fillna(0).map("{:.3f}".format),
    "95% CI of diff": "[" + g["ci_low"].mean().map("{:+.3f}".format) + ", "
    + g["ci_high"].mean().map("{:+.3f}".format) + "]",
    "same model in seeds": g.apply(lambda d: f"{int((d.by_pr_auc == d.by_recall_at_k).sum())}"
                                   f" of {len(d)}", include_groups=False)})
print("\nTest recall of the new-uid group at K, for the model chosen on validation")
print(summary.to_string())
print("\nModel chosen on validation (per seed)")
print(out.pivot(index="seed", columns="k", values="by_recall_at_k").to_string())
print("by PR AUC:", out.groupby("seed")["by_pr_auc"].first().to_dict())
print(f"\nFiles in {agg}")
