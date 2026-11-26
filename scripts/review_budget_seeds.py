"""BLOCK / WARN / ALLOW under a daily review budget K, pooled over seeds.

Three parts, all from saved scores. No model is trained. Thresholds come from validation only.
    1. Recall, slip rate and alerts per day for each K, with a bootstrap CI over test days.
    2. The workload split: who handles the alerts, people or the system.
    3. Global versus segmented thresholds (rows with a uid versus rows without a uid).
Writes to <OUT_ROOT>_<suffix>/tier1_multiseed/.

Example: uv run python scripts/review_budget_seeds.py --seeds 95 96 97 98 99
Supplementary K grid (part 1 only, writes *_extra_k.csv and keeps the main files):
    uv run python scripts/review_budget_seeds.py --seeds 95 96 97 98 99 --k-grid 4 6 13 39 65 129
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fraud_exp.evaluation.review_budget import (  # noqa: E402
    apply_segmented,
    daily_topk_mask,
    segmented_at_budget,
    segmented_thresholds,
    threshold_at_budget,
    zone_masks,
    zone_metrics,
)
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context  # noqa: E402
from fraud_exp.evaluation.statistics import two_level_ci  # noqa: E402
from fraud_exp.evaluation.thresholds import threshold_at_fpr  # noqa: E402
from fraud_exp.zones import BLOCK_FPR, EXPERT_P_LOW, K_GRID  # noqa: E402

K_CURVE = list(range(25, 1525, 25))
UID_PARTS = ["card1", "addr1", "D1"]
SEG_FPR, SEG_K = 0.01, [300, 500]

ap = add_seed_args(argparse.ArgumentParser())
ap.add_argument("--k-grid", type=int, nargs="+", default=None,
                help="supplementary K grid. Runs part 1 only and writes *_extra_k.csv files")
a = ap.parse_args()
K_GRID = tuple(a.k_grid) if a.k_grid else K_GRID
EXTRA = "_extra_k" if a.k_grid else ""
ctx = load_context(a)
y_va, y_te, val, test = ctx["y_va"], ctx["y_te"], ctx["val"], ctx["test"]
day_va, day_te = ctx["day_va"], ctx["day_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]
amt_te = test["TransactionAmt"].to_numpy()
days_te = np.unique(day_te)
order = [n for n in ["catboost", "lightgbm", "xgboost", "resnet_attn", "mlp", "logreg_embed"]
         if n in common]

rows_day = np.array([(day_te == d).sum() for d in days_te])
fraud_day = np.array([y_te[day_te == d].sum() for d in days_te])
print(f"test: {len(days_te)} days, {len(y_te) / len(days_te):,.0f} rows per day, "
      f"validation: {len(np.unique(day_va))} days")
print(f"rows per day: min {rows_day.min()}, max {rows_day.max()} (first and last day can be "
      f"partial) | fraud per day: mean {fraud_day.mean():.0f}, min {fraud_day.min()}, "
      f"max {fraud_day.max()}")


def ms(df, col):
    g = df.groupby("model")[col].agg(["mean", "std"]).reindex(order)
    return g["mean"].map("{:.3f}".format) + " ± " + g["std"].fillna(0).map("{:.3f}".format)


# 1. Recall and slip rate under a daily review budget K
rows, curve = [], []
for sd, v in preds_by_seed.items():
    for name in common:
        t_block = threshold_at_fpr(y_va, v["val"][name], BLOCK_FPR)
        s_te = v["test"][name]
        for k in K_GRID:
            m = zone_metrics(y_te, s_te, day_te, k, t_block, amt_te)
            t_k = threshold_at_budget(v["val"][name], day_va, k)
            m.update(seed=sd, model=name,
                     val_threshold_alerts_per_day=float((s_te >= t_k).sum() / len(days_te)))
            rows.append(m)
        for k in K_CURVE:
            m = zone_metrics(y_te, s_te, day_te, k, t_block)
            curve.append(dict(seed=sd, model=name, k=k, recall_cum=m["recall_cum"],
                              slip_rate=m["slip_rate"], recall_policy_a=m["recall_policy_a"]))
budget, curve = pd.DataFrame(rows), pd.DataFrame(curve)
budget.to_csv(agg / f"review_budget{EXTRA}.csv", index=False)
if not EXTRA:
    curve.to_csv(agg / "review_budget_curve.csv", index=False)

TABLES = [("recall_cum", "Cumulative recall (BLOCK plus WARN)"),
          ("recall_policy_a", "Recall of policy A (review the top K only)"),
          ("alerts_per_day", "Alerts per day (BLOCK plus WARN)"),
          ("slip_rate", "Fraud slipping into ALLOW (share of all fraud)"),
          ("recall_block", "Recall of BLOCK"),
          ("fpr_block", "FPR of BLOCK (target = BLOCK_FPR)"),
          ("precision_block", "Precision of BLOCK"), ("precision_warn", "Precision of WARN"),
          ("precision_cum", "Cumulative precision (BLOCK plus WARN)"),
          ("recall_amount", "Share of the fraud amount in BLOCK plus WARN"),
          ("fpr_cum", "Cumulative FPR"), ("allow_fraud_rate", "Fraud rate inside ALLOW"),
          ("val_threshold_alerts_per_day",
           "Alerts per day with the threshold frozen on validation")]
for col, title in TABLES:
    print(f"\n{title} (mean ± std over seeds, test)")
    print(pd.DataFrame({f"K={k}": ms(budget[budget.k == k], col) for k in K_GRID}).to_string())

# Two-level bootstrap 95% CI (test days and seeds) of the mean over seeds of the cumulative recall
# and of its gain over policy A. Every seed uses the same resampled days. With an expert who
# recognises a fraud in WARN with probability p = EXPERT_P_LOW, the three zones exceed the same
# total alerts reviewed by the expert by (1 - p) recall_block, and policy A by
# recall_block + p (recall_warn - recall_policy_a).
rng = np.random.default_rng(a.boot_seed)
day_idx = [np.flatnonzero(day_te == d) for d in days_te]
draws = rng.integers(0, len(days_te), size=(a.n_boot, len(days_te)))
ci_rows = []
for name in order:
    for k in K_GRID:
        r_seeds, d_seeds, g_seeds, p_seeds = [], [], [], []
        p = EXPERT_P_LOW
        for v in preds_by_seed.values():
            t_block = threshold_at_fpr(y_va, v["val"][name], BLOCK_FPR)
            block, _, alert = zone_masks(v["test"][name], day_te, k, t_block)
            hit = alert & (y_te == 1)
            tp_b = np.array([(block[ix] & (y_te[ix] == 1)).sum() for ix in day_idx])
            hit_a = daily_topk_mask(v["test"][name], day_te, k) & (y_te == 1)
            tp = np.array([hit[ix].sum() for ix in day_idx])
            tp_a = np.array([hit_a[ix].sum() for ix in day_idx])
            pos = np.array([(y_te[ix] == 1).sum() for ix in day_idx])
            r_seeds.append(tp[draws].sum(1) / pos[draws].sum(1))
            r_d = (tp - tp_a)[draws].sum(1) / pos[draws].sum(1)      # three zones minus policy A
            d_seeds.append(r_d)
            g_seeds.append((1 - p) * tp_b[draws].sum(1) / pos[draws].sum(1))
            p_seeds.append((tp_b + p * (tp - tp_b - tp_a))[draws].sum(1) / pos[draws].sum(1))
        (lo, hi), (dlo, dhi), (glo, ghi), (plo, phi) = (
            two_level_ci(x, seed=a.boot_seed) for x in (r_seeds, d_seeds, g_seeds, p_seeds))
        ci_rows.append(dict(model=name, k=k, ci_low=lo, ci_high=hi,
                            diff_vs_a_low=dlo, diff_vs_a_high=dhi,
                            gap_equal_total_p_low_low=glo, gap_equal_total_p_low_high=ghi,
                            diff_vs_a_p_low_low=plo, diff_vs_a_p_low_high=phi))
ci = pd.DataFrame(ci_rows)
ci.to_csv(agg / f"review_budget_recall_ci{EXTRA}.csv", index=False)
print("\nCumulative recall, two-level bootstrap 95% CI over test days and seeds")
print(ci.assign(ci=lambda d: "[" + d.ci_low.map("{:.3f}".format) + ", "
                + d.ci_high.map("{:.3f}".format) + "]")
      .pivot(index="model", columns="k", values="ci").reindex(order).to_string())
print("\nThree zones minus policy A: the zones beat A when the interval excludes 0")
print(ci.assign(ci=lambda d: "[" + d.diff_vs_a_low.map("{:.3f}".format) + ", "
                + d.diff_vs_a_high.map("{:.3f}".format) + "]")
      .pivot(index="model", columns="k", values="ci").reindex(order).to_string())
if EXTRA:
    raise SystemExit(f"\nSupplementary K grid {K_GRID}: files *{EXTRA}.csv in {agg}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, (col, title) in zip(axes, [("recall_cum", "Fraud caught (recall)"),
                                   ("slip_rate", "Fraud slipping into ALLOW")], strict=True):
    g_ = curve.groupby(["model", "k"])[col].agg(["mean", "std"]).fillna(0)
    for name in order:
        mu, sd_ = g_.loc[name]["mean"], g_.loc[name]["std"]
        ax.plot(mu.index, mu.values, label=name)
        ax.fill_between(mu.index, (mu - sd_).values, (mu + sd_).values, alpha=0.15)
    for k in K_GRID:
        ax.axvline(k, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("transactions reviewed per day (K)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(agg / "review_budget_curve.png", dpi=130)

# 2. Workload split of the three zones
rows = []
cols = ["recall_cum", "recall_policy_a_equal_total", "alerts_per_day", "block_per_day",
        "block_false_per_day", "warn_per_day"]
for sd, v in preds_by_seed.items():
    for name in common:
        t_block = threshold_at_fpr(y_va, v["val"][name], BLOCK_FPR)
        for k in K_GRID:
            m = zone_metrics(y_te, v["test"][name], day_te, k, t_block)
            rows.append(dict(seed=sd, model=name, k=k, **{c: m[c] for c in cols}))
split = pd.DataFrame(rows)
split.to_csv(agg / "review_workload_split.csv", index=False)
for col, title in [("recall_cum", "Cumulative recall of the three zones"),
                   ("recall_policy_a_equal_total",
                    "Recall of policy A at the same total alerts (equal when there are no ties)"),
                   ("block_per_day", "BLOCK per day, people do not review these"),
                   ("block_false_per_day", "Legitimate rows blocked per day, the cost of BLOCK"),
                   ("alerts_per_day", "Total alerts per day")]:
    print(f"\n{title} (mean ± std over seeds, test)")
    print(pd.DataFrame({f"K={k}": ms(split[split.k == k], col) for k in K_GRID}).to_string())

# 3. Global versus segmented thresholds. Group = has a uid or not (label free).
grp_va = np.where(val[UID_PARTS].notna().all(axis=1).to_numpy(), "uid", "no_uid")
grp_te = np.where(test[UID_PARTS].notna().all(axis=1).to_numpy(), "uid", "no_uid")
print(f"\nno uid: validation {np.mean(grp_va == 'no_uid'):.1%} of rows, "
      f"test {np.mean(grp_te == 'no_uid'):.1%} of rows")
no_te = grp_te == "no_uid"


def seg_row(sd, name, rule, alert):
    pos_no, neg_no = int(((y_te == 1) & no_te).sum()), int(((y_te == 0) & no_te).sum())
    return dict(
        seed=sd, model=name, rule=rule, alerts_per_day=alert.sum() / len(days_te),
        recall=(alert & (y_te == 1)).sum() / max(int(y_te.sum()), 1),
        recall_no_uid=(alert & no_te & (y_te == 1)).sum() / max(pos_no, 1),
        recall_uid=(alert & ~no_te & (y_te == 1)).sum()
        / max(int(((y_te == 1) & ~no_te).sum()), 1),
        fpr_no_uid=(alert & no_te & (y_te == 0)).sum() / max(neg_no, 1),
        fpr_uid=(alert & ~no_te & (y_te == 0)).sum() / max(int(((y_te == 0) & ~no_te).sum()), 1),
        queue_share_no_uid=(alert & no_te).sum() / max(int(alert.sum()), 1))


seg_rows = []
for sd, v in preds_by_seed.items():
    for name in common:
        s_va, s_te = v["val"][name], v["test"][name]
        seg_rows.append(seg_row(sd, name, f"global FPR {SEG_FPR:.0%}",
                                s_te >= threshold_at_fpr(y_va, s_va, SEG_FPR)))
        t = segmented_thresholds(y_va, s_va, grp_va, SEG_FPR, threshold_at_fpr)
        seg_rows.append(seg_row(sd, name, f"segmented FPR {SEG_FPR:.0%}",
                                apply_segmented(s_te, grp_te, t)))
        for k in SEG_K:
            seg_rows.append(seg_row(sd, name, f"global K={k}", daily_topk_mask(s_te, day_te, k)))
            seg_rows.append(seg_row(sd, name, f"global threshold from validation, K={k}",
                                    s_te >= threshold_at_budget(s_va, day_va, k)))
            t = segmented_at_budget(y_va, s_va, grp_va, day_va, k, threshold_at_fpr)
            seg_rows.append(seg_row(sd, name, f"segmented, K={k}",
                                    apply_segmented(s_te, grp_te, t)))
seg = pd.DataFrame(seg_rows)
seg.to_csv(agg / "segmented_thresholds.csv", index=False)
for rule in seg.rule.unique():
    sub = seg[seg.rule == rule]
    tab = pd.DataFrame({c: ms(sub, c) for c in ["alerts_per_day", "recall", "recall_no_uid",
                                                "recall_uid", "fpr_no_uid", "fpr_uid",
                                                "queue_share_no_uid"]})
    print(f"\n{rule} (mean ± std over seeds, test)")
    print(tab.to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
x, w = np.arange(len(order)), 0.38
for ax, col, title in zip(axes, ["recall", "recall_no_uid", "fpr_no_uid"],
                          ["Recall, all rows", "Recall, rows without uid",
                           "FPR, rows without uid"], strict=True):
    for j, rule in enumerate([f"global FPR {SEG_FPR:.0%}", f"segmented FPR {SEG_FPR:.0%}"]):
        vals = seg[seg.rule == rule].groupby("model")[col].mean().reindex(order)
        ax.bar(x + (j - 0.5) * w, vals.values, w, label=rule)
    ax.set_xticks(x, order, rotation=25, ha="right")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
axes[2].axhline(SEG_FPR, color="k", ls="--", lw=1)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(agg / "segmented_thresholds.png", dpi=130)
print(f"\nFiles in {agg}")
