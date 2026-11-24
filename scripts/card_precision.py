"""Card precision CP_k and normalised NCP_k (Dal Pozzolo et al., 2018) on the test set.

Each day, the k cards with the highest score are the alerts. A transaction without uid is its own
card (a virtual single-use card). Reads the saved scores of every seed, no model is trained.
Mean over days for each seed, then mean ± std over seeds. The 95% CI of the seed mean resamples
test days only, so it is not the two-level CI of fraud_exp.evaluation.statistics.
Days without a fraudulent card are left out of both CP_k and NCP_k (n_days_used counts the others).
Writes card_precision.csv to <OUT_ROOT>_<suffix>/tier1_multiseed/.

Example: uv run python scripts/card_precision.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd

from fraud_exp.evaluation.card_groups import test_entities
from fraud_exp.evaluation.review_budget import card_precision_by_day
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.zones import K_GRID

ap = add_seed_args(argparse.ArgumentParser())
a = ap.parse_args()
ctx = load_context(a)
y_te, day_te = ctx["y_te"], ctx["day_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]
entity = test_entities(ctx["train"], ctx["val"], ctx["test"])
print(f"test rows {len(y_te):,} | entities {len(np.unique(entity)):,} | "
      f"rows without uid {int((entity < 0).sum()):,}")

n_days = len(np.unique(day_te))
draws = np.random.default_rng(a.boot_seed).integers(0, n_days, size=(a.n_boot, n_days))
rows = []
for name in common:
    for k in K_GRID:
        per_seed = [card_precision_by_day(y_te, v["test"][name], day_te, entity, k)
                    for v in preds_by_seed.values()]
        n_used = int(np.isfinite(per_seed[0][1]).sum())   # days with a fraudulent card
        row = dict(model=name, k=k, n_days_used=n_used)
        for label, i in (("cp", 1), ("ncp", 2)):
            mat = np.array([p[i] for p in per_seed])         # seeds x days, NaN = no fraud card
            by_seed = np.nanmean(mat, axis=1)
            boot = np.nanmean(mat.mean(axis=0)[draws], axis=1)   # seed mean, resampled days
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row.update({f"{label}_mean": by_seed.mean(),
                        f"{label}_std": by_seed.std(ddof=1) if len(by_seed) > 1 else np.nan,
                        f"{label}_ci_low": lo, f"{label}_ci_high": hi})
        rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(agg / "card_precision.csv", index=False)

order = [n for n in ["catboost", "lightgbm", "xgboost", "resnet_attn", "mlp", "logreg_embed"]
         if n in common]
for label in ("cp", "ncp"):
    t = out.assign(v=out[f"{label}_mean"].map("{:.3f}".format) + " ± "
                   + out[f"{label}_std"].fillna(0).map("{:.3f}".format)
                   + " [" + out[f"{label}_ci_low"].map("{:.3f}".format) + ", "
                   + out[f"{label}_ci_high"].map("{:.3f}".format) + "]")
    print(f"\n{label.upper()}_k, mean ± std over seeds [95% CI over test days]")
    print(t.pivot(index="model", columns="k", values="v").reindex(order).to_string())
print(f"\nFiles in {agg}")
