"""Evaluation by four card groups on the test set, for every seed.

Groups: known fraud card, seen with no fraud, new card, and rows without a uid. They read labels
to describe results and never feed a model. Thresholds come from validation only.
The printed row and fraud counts are checked against the counts of the reference experiments.
If a line says DIFFERENT, the split or the uid rule differs and the tables must not be used.
Writes by_card_group.csv (per seed) and by_card_group_ci.csv (two-level bootstrap CI over test
days and seeds) to <OUT_ROOT>_<suffix>/tier1_multiseed/.

Example: uv run python scripts/eval_card_groups.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_exp.evaluation.card_groups import (
    EXPECTED,
    GROUPS,
    assign_card_status,
    assign_card_status_val,
)
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.evaluation.statistics import day_block_rates, two_level_ci
from fraud_exp.evaluation.thresholds import threshold_at_fpr
from fraud_exp.zones import FPR_TARGETS

ap = add_seed_args(argparse.ArgumentParser())
a = ap.parse_args()
ctx = load_context(a)
y_va, y_te = ctx["y_va"], ctx["y_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]

status = assign_card_status(ctx["train"], ctx["val"], ctx["test"], y_te)
for g_, (n_, f_) in EXPECTED.items():
    m_ = status == g_
    ok = (int(m_.sum()), int(y_te[m_].sum())) == (n_, f_)
    print(f"{g_:18s} rows {int(m_.sum()):6d} (expected {n_:6d}) "
          f"fraud {int(y_te[m_].sum()):4d} (expected {f_:4d})", "OK" if ok else "<-- DIFFERENT")

masks = {g: np.isin(status, s) for g, s in GROUPS.items()}
info = pd.DataFrame({"rows": {g: int(m.sum()) for g, m in masks.items()},
                     "fraud": {g: int(y_te[m].sum()) for g, m in masks.items()}})
info["fraud_rate"] = info["fraud"] / info["rows"]
info["fraud_share"] = info["fraud"] / int(y_te.sum())
print("\nGroups of the test set")
print(info.round(4).to_string())

status_va = assign_card_status_val(ctx["train"], ctx["val"], y_va)
info_va = pd.DataFrame({"rows": {g: int(np.isin(status_va, s).sum()) for g, s in GROUPS.items()},
                        "fraud": {g: int(y_va[np.isin(status_va, s)].sum())
                                  for g, s in GROUPS.items()}})
info_va["fraud_rate"] = info_va["fraud"] / info_va["rows"]
print("\nGroups of the validation set (labels from train only)")
print(info_va.round(4).to_string())

# Bootstrap over test days. The same resamples are used for every model, seed and group.
_, day_codes = np.unique(ctx["day_te"], return_inverse=True)
draws = np.random.default_rng(a.boot_seed).integers(
    0, day_codes.max() + 1, size=(a.n_boot, day_codes.max() + 1))

rows, boot = [], {}   # boot: per-seed draws of recall and FPR for the two-level CI
for sd, v in preds_by_seed.items():
    for name in common:
        for tgt in FPR_TARGETS:
            hit = v["test"][name] >= threshold_at_fpr(y_va, v["val"][name], tgt)
            for g, m in masks.items():
                pos, neg = int((y_te[m] == 1).sum()), int((y_te[m] == 0).sum())
                boot.setdefault((name, g, tgt), []).append(
                    day_block_rates(y_te[m], hit[m], day_codes[m], draws))
                rows.append(dict(seed=sd, model=name, group=g, target_fpr=tgt,
                                 recall=float((hit & m & (y_te == 1)).sum() / max(pos, 1)),
                                 fpr=float((hit & m & (y_te == 0)).sum() / max(neg, 1))))
        for g, m in masks.items():
            pos = int((y_te[m] == 1).sum())
            pr = float(average_precision_score(y_te[m], v["test"][name][m])) if pos >= 2 else np.nan
            rows.append(dict(seed=sd, model=name, group=g, target_fpr=np.nan, pr_auc=pr))
cg = pd.DataFrame(rows)
cg["fpr_ratio"] = cg["fpr"] / cg["target_fpr"]
cg.to_csv(agg / "by_card_group.csv", index=False)
# two-level bootstrap 95% CI (test days and seeds) of the mean over seeds
ci_rows = []
for (name, g, tgt), b in boot.items():
    (r_lo, r_hi), (f_lo, f_hi) = (two_level_ci([x[i] for x in b], seed=a.boot_seed) for i in (0, 1))
    ci_rows.append(dict(model=name, group=g, target_fpr=tgt, recall_lo=r_lo, recall_hi=r_hi,
                        fpr_ratio_lo=f_lo / tgt, fpr_ratio_hi=f_hi / tgt))
ci = pd.DataFrame(ci_rows)
ci.to_csv(agg / "by_card_group_ci.csv", index=False)

order = [n for n in ["catboost", "lightgbm", "xgboost", "resnet_attn", "mlp", "logreg_embed"]
         if n in common]


def ms(df, col):
    s = df.groupby("model")[col].agg(["mean", "std"]).reindex(order)
    return s["mean"].map("{:.3f}".format) + " ± " + s["std"].fillna(0).map("{:.3f}".format)


print(f"\n{len(preds_by_seed)} seeds: {sorted(preds_by_seed)}")
for g in GROUPS:
    sub = cg[cg.group == g]
    print(f"\n{g} (mean ± std over seeds). FPR / target at 1% is the actual FPR of the group "
          "divided by 1%.")
    print(pd.DataFrame({"PR AUC": ms(sub[sub.target_fpr.isna()], "pr_auc"),
                        **{f"Recall FPR {t:.1%}": ms(sub[sub.target_fpr == t], "recall")
                           for t in FPR_TARGETS},
                        "FPR / target 1%": ms(sub[sub.target_fpr == 0.01], "fpr_ratio")}
                       ).to_string())

print("\nTwo-level bootstrap 95% CI over test days and seeds (recall at FPR 1%)")
ci = ci[ci.target_fpr == 0.01].set_index(["group", "model"])
cell = "[" + ci.recall_lo.map("{:.3f}".format) + ", " + ci.recall_hi.map("{:.3f}".format) + "]"
print(cell.unstack("group").reindex(order).to_string())
print(f"\nFiles in {agg}")
