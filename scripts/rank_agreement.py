"""Does the model ranking by PR AUC agree with the ranking by new-card recall at K?

For each daily budget K, Spearman's rho between two numbers of the six models on the test set:
    PR AUC over all test rows (mean over seeds)
    recall of the "new uid" group in the top K per day (mean over seeds)
rho and its p-value use the six model means (n = 6, so the power is low). The 95% CI resamples
test days only, with the same resampled days for every model and every metric. It is not the
two-level CI of fraud_exp.evaluation.statistics. The rho of single
seeds is also given as mean ± std over seeds.
Writes rank_agreement.csv and rank_agreement_models.csv (PR AUC and new-card recall at K of every
seed and model) to <OUT_ROOT>_<suffix>/tier1_multiseed/.

Example: uv run python scripts/rank_agreement.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from fraud_exp.evaluation.card_groups import GROUPS, assign_card_status
from fraud_exp.evaluation.review_budget import daily_topk_mask
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.zones import K_GRID

ap = add_seed_args(argparse.ArgumentParser())
a = ap.parse_args()
ctx = load_context(a)
y_te, day_te = ctx["y_te"], ctx["day_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]

status = assign_card_status(ctx["train"], ctx["val"], ctx["test"], y_te)
new = np.isin(status, GROUPS["New card"]) & (y_te == 1)
days = np.unique(day_te)
day_idx = [np.flatnonzero(day_te == d) for d in days]
draws = np.random.default_rng(a.boot_seed).integers(0, len(days), size=(a.n_boot, len(days)))
pos_day = np.array([new[ix].sum() for ix in day_idx])
assert pos_day[draws].sum(1).min() > 0, "a resample has no new-card fraud"
seeds = list(preds_by_seed)

# new-card frauds found per day, for every seed, model and K
tp = {(sd, m, k): np.array([(daily_topk_mask(v["test"][m], day_te, k) & new)[ix].sum()
                            for ix in day_idx])
      for sd, v in preds_by_seed.items() for m in common for k in K_GRID}


def rho(x, y):
    return float(spearmanr(x, y).statistic)


# point estimates on the full test set
pr = {(sd, m): average_precision_score(y_te, v["test"][m])
      for sd, v in preds_by_seed.items() for m in common}
pr_mean = np.array([np.mean([pr[sd, m] for sd in seeds]) for m in common])
rec_mean = {k: np.array([np.mean([tp[sd, m, k].sum() for sd in seeds]) / pos_day.sum()
                         for m in common]) for k in K_GRID}

# bootstrap over days: PR AUC needs the resampled rows, recall needs the resampled day counts
boot = {k: [] for k in K_GRID}
for b in range(a.n_boot):
    idx = np.concatenate([day_idx[i] for i in draws[b]])
    pr_b = np.array([np.mean([average_precision_score(y_te[idx], preds_by_seed[sd]["test"][m][idx])
                              for sd in seeds]) for m in common])
    n_b = pos_day[draws[b]].sum()
    for k in K_GRID:
        rec_b = np.array([np.mean([tp[sd, m, k][draws[b]].sum() for sd in seeds]) / n_b
                          for m in common])
        boot[k].append(rho(pr_b, rec_b))

rows = []
for k in K_GRID:
    r = spearmanr(pr_mean, rec_mean[k])
    per_seed = [rho([pr[sd, m] for m in common],
                    [tp[sd, m, k].sum() / pos_day.sum() for m in common]) for sd in seeds]
    lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
    rows.append(dict(k=k, rho=float(r.statistic), p=float(r.pvalue), ci_low=lo, ci_high=hi,
                     rho_seed_mean=np.mean(per_seed),
                     rho_seed_std=np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan))
out = pd.DataFrame(rows)
out.to_csv(agg / "rank_agreement.csv", index=False)
# the values behind rho, one row per seed and model, so the paper can list them
pd.DataFrame([{"seed": sd, "model": m, "pr_auc": pr[sd, m],
               **{f"recall_new_k{k}": tp[sd, m, k].sum() / pos_day.sum() for k in K_GRID}}
              for sd in seeds for m in common]).to_csv(agg / "rank_agreement_models.csv",
                                                       index=False)

print("\nSpearman rho between PR AUC and new-card recall at K (n = 6 models)")
print(out.assign(**{"95% CI": "[" + out.ci_low.map("{:+.2f}".format) + ", "
                    + out.ci_high.map("{:+.2f}".format) + "]"})[
    ["k", "rho", "p", "95% CI", "rho_seed_mean", "rho_seed_std"]].round(3).to_string(index=False))
table = pd.DataFrame({"PR AUC": pr_mean, **{f"recall K={k}": rec_mean[k] for k in K_GRID}},
                     index=common).sort_values("PR AUC", ascending=False)
print("\nModels sorted by PR AUC (mean over seeds)")
print(table.round(3).to_string())
print(f"\nFiles in {agg}")
