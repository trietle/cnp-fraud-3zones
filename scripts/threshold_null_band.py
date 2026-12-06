"""Reference band for the realised FPR / target FPR when the test data follows the validation data.

The threshold tau(alpha) is estimated from the few legitimate validation rows in the upper tail, and
a test window holds few false positives. Both make FPR_W(tau) / alpha vary even without any shift.
This script simulates that variation from the validation data alone, so the validation days play
the role of the population (null hypothesis: no shift between validation and test).

For each seed, model, target alpha and test window W, and for each of n_boot draws:
    1. resample the validation days with replacement (day blocks) and choose tau* on the resample
       with the same rule as threshold_at_fpr (lowest threshold whose FPR <= alpha)
    2. draw n_W further validation days with replacement, where n_W is the length of W in days, and
       measure the FPR of the rule s >= tau* on them
The 2.5% and 97.5% quantiles of FPR / alpha over the draws form the reference band. A ratio outside
the band is evidence of a shift. The band "threshold only" skips step 2 and measures the FPR of tau*
on the full validation set, so it isolates the error of the threshold itself.
The same draws are used for every seed and model. Window W "all" is the whole test set.

Also reports, per seed, model and alpha, the number k_val of legitimate validation rows with a
score >= tau, which pins the threshold (relative error of the tail probability about 1/sqrt(k_val)
under independence).

Variance matching (for comparing two datasets at the same sampling error):
    --val-neg-target N  keep only the last validation days, closest to the test set, until they
                        hold N legitimate rows. tau and the band are then computed on these days.
    --window-days L     consecutive test windows of L days from the start of the test set, instead
                        of --n-windows equal windows. The remainder at the end is dropped.
    --val-days F N      keep N consecutive validation days from the F-th day (0 = first), instead of
                        --val-neg-target. Used to check that the band does not depend on which
                        validation days are kept.

Writes <OUT_ROOT>_<suffix>/tier1_multiseed/threshold_null_band<tag>.csv (one row per seed, model,
target and window, with the number of draws n_boot) and threshold_null_band<tag>_pooled.csv (the
band of the mean over seeds from a two-level bootstrap over validation days and seeds).

Example: OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 \
    uv run python scripts/threshold_null_band.py --seeds 95 96 97 98 99
"""

import argparse
import time

import numpy as np
import pandas as pd

from fraud_exp.data.loading import TIME_COL
from fraud_exp.evaluation.seed_preds import add_seed_args, load_context
from fraud_exp.evaluation.statistics import two_level_means
from fraud_exp.evaluation.thresholds import threshold_at_fpr


def weighted_threshold(s_sorted, neg_sorted, group_end, w_sorted, alpha):
    """threshold_at_fpr on a weighted sample, for many weight vectors at once.

    The rows are sorted by score, highest first. s_sorted, neg_sorted and w_sorted follow that
    order, and w_sorted has shape (n_boot, n_rows). group_end marks the last row of each run
    of equal scores. A run is a candidate threshold when one of its rows has weight > 0. Returns,
    per draw, the lowest candidate score whose weighted FPR (rows >= score) is <= alpha, or +inf
    when none is (roc_curve then starts at +inf, which flags nothing).
    """
    cum_neg = np.cumsum(w_sorted * neg_sorted, axis=1)
    total_neg = cum_neg[:, -1:]
    # the run of equal scores is present in the resample when its weight is positive. The rows
    # of a run are contiguous, so its weight is a difference of the cumulative weight.
    ends = np.flatnonzero(group_end)
    cum_w = np.cumsum(w_sorted, axis=1)[:, ends]
    run_w = np.diff(cum_w, axis=1, prepend=0)
    ok = (cum_neg[:, ends] <= alpha * total_neg) & (run_w > 0)
    # cum_neg grows along the order, so the qualifying runs form a prefix: take the last one
    last = np.where(ok.any(axis=1), ok.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1), -1)
    thr = np.full(w_sorted.shape[0], np.inf)
    has = last >= 0
    thr[has] = s_sorted[ends[last[has]]]
    return thr


ap = add_seed_args(argparse.ArgumentParser())
ap.add_argument("--targets", type=float, nargs="+", default=[0.001, 0.01])
ap.add_argument("--n-windows", type=int, default=4)
ap.add_argument("--chunk", type=int, default=100, help="draws per batch (memory)")
ap.add_argument("--val-neg-target", type=int, default=None,
                help="keep the last validation days until they hold this many legitimate rows")
ap.add_argument("--window-days", type=float, default=None,
                help="consecutive test windows of this many days (instead of --n-windows)")
ap.add_argument("--val-days", type=int, nargs=2, default=None, metavar=("FIRST", "N"),
                help="keep N consecutive validation days from day index FIRST (0 = first)")
ap.add_argument("--tag", default="", help="suffix of the output file name")
a = ap.parse_args()

ctx = load_context(a)
y_va, y_te, test = ctx["y_va"], ctx["y_te"], ctx["test"]
day_va = ctx["day_va"]
preds_by_seed, common, agg = ctx["preds_by_seed"], ctx["common"], ctx["agg"]

# optional: keep only the last validation days, closest to the test set
keep_va = np.ones(len(y_va), bool)
if a.val_neg_target:
    vdays = np.unique(day_va)[::-1]
    neg_per_day = np.array([((day_va == d) & (y_va == 0)).sum() for d in vdays])
    n_keep = int(np.searchsorted(np.cumsum(neg_per_day), a.val_neg_target) + 1)
    keep_va = np.isin(day_va, vdays[:n_keep])
    print(f"validation subset: last {n_keep} of {len(vdays)} days, "
          f"{((y_va == 0) & keep_va).sum():,} legitimate rows (target {a.val_neg_target:,})")
if a.val_days:
    vdays = np.unique(day_va)
    first, n = a.val_days
    keep_va = np.isin(day_va, vdays[first:first + n])
    print(f"validation subset: days {vdays[first]} to {vdays[first + n - 1]} of {vdays[0]} to "
          f"{vdays[-1]}, {((y_va == 0) & keep_va).sum():,} legitimate rows")
y_va, day_va = y_va[keep_va], day_va[keep_va]
for v in preds_by_seed.values():
    v["val"] = {n: p[keep_va] for n, p in v["val"].items()}

# test windows: by default the same equal-length windows as aggregate_seeds.py
t_te = test[TIME_COL].to_numpy()
if a.window_days:
    n_win = int((t_te.max() + 1 - t_te.min()) // (a.window_days * 86400))
    edges = t_te.min() + np.arange(n_win + 1) * a.window_days * 86400
    in_win = t_te < edges[-1]
else:
    n_win = a.n_windows
    edges = np.linspace(t_te.min(), t_te.max() + 1, n_win + 1)
    in_win = np.ones(len(t_te), bool)
win = np.where(in_win, np.clip(np.searchsorted(edges, t_te, side="right") - 1, 0, n_win - 1), -1)
win_days = {f"W{w + 1}": (edges[w + 1] - edges[w]) / 86400 for w in range(n_win)}
win_days["all"] = (edges[-1] - edges[0]) / 86400 if a.window_days else \
    (t_te.max() + 1 - t_te.min()) / 86400
n_eval = {w: max(1, round(d)) for w, d in win_days.items()}

days, codes = np.unique(day_va, return_inverse=True)
n_days = len(days)
neg_va = (y_va == 0)
rng = np.random.default_rng(a.boot_seed)
# step 1 draws: day counts of each resample. step 2 draws: n_W day indices per window.
counts = np.stack([np.bincount(rng.integers(0, n_days, n_days), minlength=n_days)
                   for _ in range(a.n_boot)])
eval_draws = {w: rng.integers(0, n_days, size=(a.n_boot, n)) for w, n in n_eval.items()}
print(f"validation: {n_days} day blocks, {neg_va.sum():,} legitimate rows | windows (days): "
      + ", ".join(f"{w} {d:.1f} -> {n_eval[w]}" for w, d in win_days.items()))

# pool: per-seed simulated ratios and observed ratio, per model, target and window
rows, pool = [], {}
t0 = time.time()
for sd, v in preds_by_seed.items():
    for name in common:
        s = v["val"][name]
        order = np.argsort(-s, kind="stable")
        s_sorted, neg_sorted, day_sorted = s[order], neg_va[order], codes[order]
        group_end = np.r_[s_sorted[1:] != s_sorted[:-1], True]
        p_te = v["test"][name]
        for alpha in a.targets:
            tau = threshold_at_fpr(y_va, s, alpha)
            # check of the weighted rule: weight 1 on every row must give threshold_at_fpr
            one = weighted_threshold(s_sorted, neg_sorted, group_end,
                                     np.ones((1, len(s))), alpha)[0]
            assert one == tau, f"seed {sd} {name} {alpha}: weighted rule {one} != {tau}"
            thr = np.concatenate([
                weighted_threshold(s_sorted, neg_sorted, group_end,
                                   counts[i:i + a.chunk][:, day_sorted], alpha)
                for i in range(0, a.n_boot, a.chunk)])
            # legitimate validation rows above each tau*, per day: (n_boot, n_days)
            fp_day = np.stack([np.bincount(codes, weights=neg_va & (s >= t), minlength=n_days)
                               for t in thr])
            neg_day = np.bincount(codes, weights=neg_va, minlength=n_days)
            thr_only = fp_day.sum(axis=1) / neg_day.sum() / alpha
            k_val = int((neg_va & (s >= tau)).sum())
            for w, draws in eval_draws.items():
                idx = np.arange(a.n_boot)[:, None]
                ratio = fp_day[idx, draws].sum(axis=1) / neg_day[draws].sum(axis=1) / alpha
                m = (win >= 0) if w == "all" else win == int(w[1:]) - 1
                neg_w = (y_te[m] == 0)
                obs = ((p_te[m] >= tau) & neg_w).sum() / neg_w.sum() / alpha
                pool.setdefault((name, alpha, w), []).append((ratio, obs))
                lo, med, hi = np.percentile(ratio, [2.5, 50, 97.5])
                t_lo, t_hi = np.percentile(thr_only, [2.5, 97.5])
                rows.append(dict(seed=sd, model=name, target_fpr=alpha, window=w,
                                 window_days=win_days[w], n_eval_days=n_eval[w], n_boot=a.n_boot,
                                 n_val_days=n_days, n_neg_val=int(neg_va.sum()), k_val=k_val,
                                 ratio_obs=obs, band_lo=lo, band_med=med, band_hi=hi,
                                 thr_only_lo=t_lo, thr_only_hi=t_hi,
                                 thr_only_rel_sd=thr_only.std(ddof=1) / thr_only.mean(),
                                 above_band=obs > hi, below_band=obs < lo,
                                 p_upper=(1 + (ratio >= obs).sum()) / (1 + a.n_boot)))
    print(f"seed {sd} done ({time.time() - t0:.0f}s)")

out = pd.DataFrame(rows)
out_file = agg / f"threshold_null_band{a.tag}.csv"
out.to_csv(out_file, index=False)
# band of the mean over seeds: two-level bootstrap (validation days and seeds) of the simulated
# ratio. p is the one-sided p value of the observed mean over seeds.
pooled = []
for (name, alpha, w), b in pool.items():
    sim = two_level_means([r for r, _ in b], seed=a.boot_seed)
    obs = float(np.mean([o for _, o in b]))
    lo, hi = np.percentile(sim, [2.5, 97.5])
    pooled.append(dict(model=name, target_fpr=alpha, window=w, n_boot=a.n_boot, ratio_obs=obs,
                       band_lo=lo, band_hi=hi, above_band=obs > hi,
                       p_upper=(1 + (sim >= obs).sum()) / (1 + a.n_boot)))
pooled_file = agg / f"threshold_null_band{a.tag}_pooled.csv"
pd.DataFrame(pooled).to_csv(pooled_file, index=False)
print(f"[OK] wrote {out_file} and {pooled_file}")
show = out.groupby(["target_fpr", "model", "window"])[
    ["ratio_obs", "band_lo", "band_hi", "above_band"]].agg(
    {"ratio_obs": "mean", "band_lo": "mean", "band_hi": "mean", "above_band": "sum"})
print("\nMean over seeds (above_band: number of seeds above the band)")
print(show.round(2).to_string())
