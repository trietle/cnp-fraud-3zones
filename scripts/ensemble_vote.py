"""Soft voting of CatBoost, LightGBM and ResNet+attention on the saved scores.

A small side question: does combining trees and a neural model add signal? Two rules are used,
the mean of the probabilities and the mean of the ranks. A rank is the position of a score in the
sorted validation scores of the same model, so trees and neural models share one scale.
The reference is CatBoost. The pairwise CI uses the same day blocks as the other tables, for the
smallest seed only. Not part of the XAI. Writes to <OUT_ROOT>_<suffix>/tier1_multiseed/.

Example: uv run python scripts/ensemble_vote.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.evaluation.statistics import _make_blocks, _resample_indices
from fraud_exp.evaluation.thresholds import threshold_at_fpr
from fraud_exp.zones import FPR_TARGETS

ap = add_seed_args(argparse.ArgumentParser())
a = ap.parse_args()
ctx = load_context(a)
y_va, y_te, test = ctx["y_va"], ctx["y_te"], ctx["test"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]

ENS = [n for n in ["catboost", "lightgbm", "resnet_attn"] if n in common]
if len(ENS) != 3:
    raise SystemExit("Need the scores of catboost, lightgbm and resnet_attn.")
block_ids = test["TransactionDT"].to_numpy() // 86400


def rank_to_val(p_val, p):
    """Position of p in the sorted validation scores of the same model, in [0, 1]."""
    return np.searchsorted(np.sort(p_val), p, side="right") / len(p_val)


ens_rows, pair_rows = [], []
for sd, v in preds_by_seed.items():
    cand = {"catboost": (v["val"]["catboost"], v["test"]["catboost"]),
            "mean prob": (np.mean([v["val"][n] for n in ENS], 0),
                          np.mean([v["test"][n] for n in ENS], 0)),
            "mean rank": (np.mean([rank_to_val(v["val"][n], v["val"][n]) for n in ENS], 0),
                          np.mean([rank_to_val(v["val"][n], v["test"][n]) for n in ENS], 0))}
    for label, (pv, pt) in cand.items():
        row = dict(seed=sd, model=label, pr_auc=average_precision_score(y_te, pt))
        for t_ in FPR_TARGETS:
            thr = threshold_at_fpr(y_va, pv, t_)
            row[f"recall@{t_:.1%}"] = float(((pt >= thr) & (y_te == 1)).sum() / y_te.sum())
        ens_rows.append(row)
    if sd == min(preds_by_seed):   # pairwise CI for one seed, the std over seeds is small
        blocks_ = _make_blocks(len(y_te), block_ids)
        rng_ = np.random.default_rng(a.boot_seed)
        idxs = [_resample_indices(len(y_te), rng_, blocks_) for _ in range(a.n_boot)]
        idxs = [i for i in idxs if y_te[i].min() != y_te[i].max()]
        base_ap = average_precision_score(y_te, cand["catboost"][1])
        for label in ("mean prob", "mean rank"):
            d = np.array([average_precision_score(y_te[i], cand[label][1][i])
                          - average_precision_score(y_te[i], cand["catboost"][1][i])
                          for i in idxs])
            lo, hi = np.percentile(d, [2.5, 97.5])
            pair_rows.append(dict(
                seed=sd, ensemble=label,
                diff_vs_catboost=average_precision_score(y_te, cand[label][1]) - base_ap,
                ci_low=lo, ci_high=hi, excludes_zero=bool(lo > 0 or hi < 0)))
ens = pd.DataFrame(ens_rows)
ens.to_csv(agg / "ensemble_soft_voting.csv", index=False)
cols = [c for c in ens.columns if c not in ("seed", "model")]
g = ens.groupby("model")[cols].agg(["mean", "std"])
print("\nSoft voting, test (mean ± std over seeds)")
print(pd.DataFrame({c: g[c]["mean"].map("{:.3f}".format) + " ± "
                    + g[c]["std"].fillna(0).map("{:.3f}".format) for c in cols}).to_string())
print("\nPR AUC of the ensemble minus CatBoost, bootstrap over days, one seed")
print(pd.DataFrame(pair_rows).round(4).to_string(index=False))
print(f"\nFiles in {agg}")
