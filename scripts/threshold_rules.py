"""Realised FPR of four rules that set a decline threshold at a target FPR alpha.

The rules form a 2 x 2 design: with or without a finite-sample guarantee, and fixed on validation
or re-estimated on recent labelled days. All parameters are fixed in advance.

    static       threshold_at_fpr on validation (the rule of aggregate_seeds.py)
    static_ltt   Learn-then-Test on validation, with a binomial p-value and fixed-sequence testing
                 of the thresholds (the FPR falls as the threshold rises): with n legitimate rows,
                 c is the largest count with BinomCDF(c; n, alpha) <= delta, and the threshold is
                 threshold_at_fpr at c / n. Then P(FPR > alpha) <= delta when legitimate rows are
                 exchangeable.
    rolling      for each test day d, threshold_at_fpr on the labelled days [d - D - L, d - D) of
                 validation and test. D is the label delay and L the length of the window.
                 Training days are not used, so the first test days have windows shorter than L.
    rolling_ltt  as rolling, with the static_ltt rule on each window.

Each threshold is applied to the test rows of day d (rolling) or of the whole test set (static).
Windows are the equal-length test windows of aggregate_seeds.py. The window "gap" holds the test
days after the first G days, as if a gap of G days separated validation and test (G = 7 follows the
one-week gap of Nguyen et al., AISTATS 2022). No model is retrained.

Writes <OUT_ROOT>_<RUN_SUFFIX>/tier1_multiseed/threshold_rules.csv: one row per seed, model,
target, rule and window (W1.., all, gap) with the realised FPR / target, the recall, the declines
per day and the number of test days.

Example: OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 \\
    uv run python scripts/threshold_rules.py --seeds 95 96 97 98 99
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import binom

from fraud_exp.data.loading import TIME_COL
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.evaluation.thresholds import threshold_at_fpr

ap = add_seed_args(argparse.ArgumentParser())
ap.add_argument("--targets", type=float, nargs="+", default=[0.001, 0.01])
ap.add_argument("--n-windows", type=int, default=4)
ap.add_argument("--delta", type=float, default=0.05, help="error level of the guarantee")
ap.add_argument("--window-len", type=int, default=21, help="L, labelled days per window")
ap.add_argument("--label-delay", type=int, default=7, help="D, days until a label arrives")
ap.add_argument("--gap-days", type=int, default=7, help="G, test days left out for the gap window")
a = ap.parse_args()

ctx = load_context(a)
y_va, y_te, day_va, day_te = ctx["y_va"], ctx["y_te"], ctx["day_va"], ctx["day_te"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]

# equal-length test windows, as in aggregate_seeds.py
t_te = ctx["test"][TIME_COL].to_numpy()
edges = np.linspace(t_te.min(), t_te.max() + 1, a.n_windows + 1)
win = np.clip(np.searchsorted(edges, t_te, side="right") - 1, 0, a.n_windows - 1)
y_all, day_all = np.r_[y_va, y_te], np.r_[day_va, day_te]
test_days = np.unique(day_te)
masks = {f"W{w + 1}": win == w for w in range(a.n_windows)}
masks |= {"all": np.ones(len(y_te), bool), "gap": day_te >= day_te.min() + a.gap_days}


def ltt_target(y, alpha):
    """c / n of the Learn-then-Test rule, or -1 when no count c qualifies."""
    n = int((y == 0).sum())
    c = int(binom.ppf(a.delta, n, alpha))
    c -= binom.cdf(c, n, alpha) > a.delta
    return c / n if c >= 0 else -1.0


def threshold(y, s, alpha, guaranteed):
    t = ltt_target(y, alpha) if guaranteed else alpha
    return threshold_at_fpr(y, s, t) if t >= 0 else np.inf


rows = []
for sd, v in preds_by_seed.items():
    for name in common:
        s_va, s_te = v["val"][name], v["test"][name]
        s_all = np.r_[s_va, s_te]
        for alpha in a.targets:
            flags = {}
            for rule, guaranteed in [("static", False), ("static_ltt", True)]:
                flags[rule] = s_te >= threshold(y_va, s_va, alpha, guaranteed)
            for rule, guaranteed in [("rolling", False), ("rolling_ltt", True)]:
                f = np.zeros(len(s_te), bool)
                for d in test_days:
                    cal = (day_all >= d - a.label_delay - a.window_len) & \
                          (day_all < d - a.label_delay)
                    on_d = day_te == d
                    f[on_d] = s_te[on_d] >= threshold(y_all[cal], s_all[cal], alpha, guaranteed)
                flags[rule] = f
            for rule, f in flags.items():
                for w, m in masks.items():
                    neg, pos = m & (y_te == 0), m & (y_te == 1)
                    rows.append(dict(seed=sd, model=name, target_fpr=alpha, rule=rule, window=w,
                                     fpr_ratio=(f & neg).sum() / neg.sum() / alpha,
                                     recall=(f & pos).sum() / max(pos.sum(), 1),
                                     block_per_day=(f & m).sum() / len(np.unique(day_te[m])),
                                     n_days=len(np.unique(day_te[m]))))

out = pd.DataFrame(rows)
# check: the static rule reproduces the window ratios of aggregate_seeds.py
rw = pd.read_csv(agg / "rolling_windows.csv")
chk = out[out.rule == "static"].merge(rw, on=["seed", "model", "target_fpr", "window"])
assert len(chk) and np.allclose(chk.fpr_ratio_x, chk.fpr_ratio_y), "static differs"
out.to_csv(agg / "threshold_rules.csv", index=False)
print(f"[OK] wrote {agg / 'threshold_rules.csv'} (static matches rolling_windows.csv, "
      f"{len(chk)} rows)")

pd.set_option("display.width", 200)
for alpha in a.targets:
    sel = out[out.target_fpr == alpha]
    print(f"\nRealised FPR / target at {alpha:g}, mean over seeds")
    print(sel.pivot_table(index=["model", "rule"], columns="window", values="fpr_ratio")
          .round(2).to_string())
    print(f"\nRecall of the flagged set at {alpha:g} (whole test), mean over seeds")
    print(sel[sel.window == "all"].pivot_table(index="model", columns="rule", values="recall")
          .round(3).to_string())
