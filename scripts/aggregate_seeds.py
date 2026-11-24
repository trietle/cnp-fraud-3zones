"""Mean and std over seeds, bootstrap 95% CI, pairwise tests and sliding windows on the test set.

Reads the saved scores of every seed. No model is trained. Thresholds come from validation only.
The bootstrap resamples whole days, and every CI of a mean over seeds is a two-level bootstrap
over days and seeds (statistics.two_level_ci). Writes to <OUT_ROOT>_<suffix>/tier1_multiseed/.

Example: uv run python scripts/aggregate_seeds.py --seeds 95 96 97 98 99
"""

import argparse
import time

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fraud_exp.data.loading import TIME_COL  # noqa: E402
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context  # noqa: E402
from fraud_exp.evaluation.statistics import (  # noqa: E402
    PR_AUC,
    bootstrap_seeds,
    day_block_rates,
    format_summary,
    pairwise_vs_reference,
    recall_metric_name,
    summarize_seeds,
    two_level_ci,
)
from fraud_exp.evaluation.thresholds import threshold_at_fpr  # noqa: E402
from fraud_exp.zones import FPR_TARGETS  # noqa: E402

ap = add_seed_args(argparse.ArgumentParser())
ap.add_argument("--n-windows", type=int, default=4)
ap.add_argument("--window-fpr", type=float, default=0.01, help="FPR level shown in the tables")
a = ap.parse_args()

ctx = load_context(a)
y_va, y_te, test = ctx["y_va"], ctx["y_te"], ctx["test"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]

# 1. Bootstrap on the test set, one block per day, and the mean over seeds
block_ids = test[TIME_COL].to_numpy() // 86400
t0 = time.time()
long, draws = bootstrap_seeds(y_va, y_te, preds_by_seed, threshold_at_fpr, list(FPR_TARGETS),
                              n_boot=a.n_boot, seed=a.boot_seed, block_ids=block_ids)
print(f"bootstrap done in {time.time() - t0:.0f}s | draws per model and metric: "
      f"{long['n_boot'].min()}")
summary = summarize_seeds(long, draws, seed=a.boot_seed)
long.to_csv(agg / "bootstrap_per_seed.csv", index=False)
summary.to_csv(agg / "seed_bootstrap_table.csv", index=False)

cols = [PR_AUC] + [recall_metric_name(x) for x in FPR_TARGETS]
order = summary[summary.metric == PR_AUC].sort_values("mean", ascending=False).model
shown = format_summary(summary)
tab_mean, tab_ci = shown["mean ± std"][cols].loc[order], shown["95% CI"][cols].loc[order]
pd.concat({"mean ± std": tab_mean, "95% CI": tab_ci}, axis=1).to_csv(
    agg / "seed_bootstrap_table_formatted.csv")
print("\nMean ± std over seeds (test)")
print(tab_mean.to_string())
print("\nTwo-level bootstrap 95% CI [2.5%, 97.5%] of the mean over seeds (test)")
print(tab_ci.to_string())

# 2. Is the difference to the best model real?
pair = pairwise_vs_reference(long, draws, seed=a.boot_seed)
pair.to_csv(agg / "pairwise_significance.csv", index=False)
print(f"\nReference: {pair.reference.iloc[0]}. diff = reference minus the other model.")
print("significant = the two-level 95% CI of the mean difference excludes 0.")
for k in cols:
    tab = pair[pair.metric == k].set_index("model")[
        ["diff", "ci_low", "ci_high", "n_seeds", "significant"]]
    print(f"\n{k}")
    print(tab.round(4).to_string())
tied = pair[(pair.metric == PR_AUC) & ~pair.significant].model.tolist()
print("\nPR AUC not separated from the reference:", tied or "none")

# 3. Sliding windows on the test set: actual FPR and recall over time
n_win = a.n_windows
t_te = test[TIME_COL].to_numpy()
edges = np.linspace(t_te.min(), t_te.max() + 1, n_win + 1)
win = np.clip(np.searchsorted(edges, t_te, side="right") - 1, 0, n_win - 1)
info = pd.DataFrame({"rows": np.bincount(win, minlength=n_win),
                     "fraud": [int(y_te[win == w].sum()) for w in range(n_win)],
                     "days": np.diff(edges) / 86400}, index=[f"W{w + 1}" for w in range(n_win)])
info["fraud_rate"] = info["fraud"] / info["rows"]
print("\nWindows of the test set")
print(info.round(4).to_string())

rows, thrs = [], {}
for sd, v in preds_by_seed.items():
    for name in common:
        for tgt in FPR_TARGETS:
            thr = thrs[sd, name, tgt] = threshold_at_fpr(y_va, v["val"][name], tgt)
            for w in range(n_win):
                m = win == w
                y_w, p_w = y_te[m], v["test"][name][m]
                neg, pos = (y_w == 0).sum(), (y_w == 1).sum()
                rows.append(dict(seed=sd, model=name, target_fpr=tgt, window=f"W{w + 1}",
                                 fpr=float(((p_w >= thr) & (y_w == 0)).sum() / max(neg, 1)),
                                 recall=float(((p_w >= thr) & (y_w == 1)).sum() / max(pos, 1)),
                                 pr_auc=float(average_precision_score(y_w, p_w))))
roll = pd.DataFrame(rows)
roll["fpr_ratio"] = roll["fpr"] / roll["target_fpr"]
roll.to_csv(agg / "rolling_windows.csv", index=False)

# Two-level bootstrap CI of the window means over seeds. Days inside one window are resampled.
# The threshold stays the one chosen on validation. The same resamples serve every model and seed.
rng = np.random.default_rng(a.boot_seed)
ci_rows = []
for w in range(n_win):
    m = win == w
    days_w, codes_w = np.unique(block_ids[m], return_inverse=True)
    draws_w = rng.integers(0, len(days_w), size=(a.n_boot, len(days_w)))
    for name in common:
        for tgt in FPR_TARGETS:
            rec, fpr = zip(*(day_block_rates(y_te[m], v["test"][name][m] >= thrs[sd, name, tgt],
                                             codes_w, draws_w)
                             for sd, v in preds_by_seed.items()), strict=True)
            (r_lo, r_hi), (f_lo, f_hi) = (two_level_ci(x, seed=a.boot_seed) for x in (rec, fpr))
            ci_rows.append(dict(model=name, target_fpr=tgt, window=f"W{w + 1}",
                                n_days=len(days_w), recall_lo=r_lo, recall_hi=r_hi,
                                fpr_ratio_lo=f_lo / tgt, fpr_ratio_hi=f_hi / tgt))
ci = pd.DataFrame(ci_rows)
ci.to_csv(agg / "rolling_windows_ci.csv", index=False)


def mean_std(df, col):
    g = df.groupby(["model", "window"])[col].agg(["mean", "std"])
    return (g["mean"].map("{:.3f}".format) + " ± "
            + g["std"].fillna(0).map("{:.3f}".format)).unstack("window")


sel = roll[roll.target_fpr == a.window_fpr]
order = [n for n in ["lightgbm", "xgboost", "catboost", "mlp", "resnet_attn", "logreg_embed"]
         if n in common]
titles = [("pr_auc", "PR AUC per window"),
          ("fpr_ratio", f"Actual FPR / target (target {a.window_fpr:.1%}, 1.0 is on target)"),
          ("recall", f"Recall at FPR {a.window_fpr:.1%}")]
for col, title in titles:
    print(f"\n{title} (mean ± std over seeds)")
    print(mean_std(sel, col).loc[order].to_string())

ci_sel = ci[ci.target_fpr == a.window_fpr].set_index(["model", "window"])
print(f"\nTwo-level bootstrap 95% CI over the days inside each window and the seeds "
      f"(about {ci_sel.n_days.mean():.0f} days per window)")
for col, title in [("fpr_ratio", "Actual FPR / target"),
                   ("recall", f"Recall at FPR {a.window_fpr:.1%}")]:
    cell = ("[" + ci_sel[f"{col}_lo"].map("{:.3f}".format) + ", "
            + ci_sel[f"{col}_hi"].map("{:.3f}".format) + "]")
    print(f"\n{title}")
    print(cell.unstack("window").loc[order].to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
for ax, (col, title) in zip(axes, [("fpr_ratio", f"Actual FPR / target {a.window_fpr:.1%}"),
                                   ("recall", f"Recall at FPR {a.window_fpr:.1%}"),
                                   ("pr_auc", "PR AUC")], strict=True):
    g_ = sel.groupby(["model", "window"])[col].agg(["mean", "std"]).fillna(0)
    for name in order:
        mu, sd_ = g_.loc[name]["mean"], g_.loc[name]["std"]
        ax.plot(mu.index, mu.values, marker="o", label=name)
        ax.fill_between(mu.index, (mu - sd_).values, (mu + sd_).values, alpha=0.15)
    if col == "fpr_ratio":
        ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_title(title)
    ax.set_xlabel("window of the test set (time order)")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(agg / "rolling_windows.png", dpi=130)
print(f"\nFiles in {agg}")
