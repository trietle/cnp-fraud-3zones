"""Statistics over training seeds and the bootstrap on the test split.

Important limits:
* The std across training seeds measures training variability only. It is not a confidence
  interval for performance on future transactions.
* The bootstrap resamples blocks (here one block per day), because transactions of one day are
  not independent. All seeds share the same resampled days.
* The CI of a mean over seeds is a two-level bootstrap (two_level_ci): each draw resamples the
  days and, independently, the seeds. It covers test-set noise and training noise together.
* A difference between two models is called significant when the two-level CI of its mean over
  seeds excludes zero.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_exp.zones import FPR_TARGETS

MetricFn = Callable[[np.ndarray, np.ndarray], float]
PR_AUC = "pr_auc"


def _make_blocks(n: int, block_ids) -> list[np.ndarray] | None:
    """Row indices of each block, computed once. None means resample single rows."""
    if block_ids is None:
        return None
    ids = np.asarray(block_ids)
    order = np.argsort(ids, kind="stable")
    _, start = np.unique(ids[order], return_index=True)
    return np.split(order, start[1:])


def _resample_indices(n: int, rng: np.random.Generator, blocks: list[np.ndarray] | None):
    if blocks is None:
        return rng.integers(0, n, n)
    chosen = rng.integers(0, len(blocks), len(blocks))
    return np.concatenate([blocks[i] for i in chosen])


def two_level_means(per_seed, seed: int = 0) -> np.ndarray:
    """Two-level bootstrap draws of the mean over seeds.

    per_seed has shape (n_seeds, n_boot). Column b holds the statistic of every seed on the same
    resampled days b. Each draw b also resamples the seeds with replacement. NaN draws are ignored.
    """
    lengths = {len(d) for d in per_seed}
    assert len(lengths) == 1, f"every seed needs the same draws on the same days, got {lengths}"
    x = np.asarray(per_seed, dtype=float)
    pick = np.random.default_rng(seed).integers(0, x.shape[0], size=x.shape)
    return np.nanmean(x[pick, np.arange(x.shape[1])], axis=0)


def two_level_ci(per_seed, ci_alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile CI of the mean over seeds from the two-level bootstrap (two_level_means)."""
    mean = two_level_means(per_seed, seed)
    return (float(np.nanquantile(mean, ci_alpha / 2)),
            float(np.nanquantile(mean, 1 - ci_alpha / 2)))


def aggregate_seeds(df: pd.DataFrame, group_cols: list[str],
                    metric_cols: list[str]) -> pd.DataFrame:
    """Mean and sample std (ddof=1) per group. n_seeds is reported. Std is NaN for n=1."""
    g = df.groupby(group_cols, dropna=False)
    out = g[metric_cols].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_seeds"] = g.size()
    return out.reset_index()


def recall_metric_name(target: float) -> str:
    return f"recall@{target:.1%}"


def recall_at_threshold(threshold: float) -> MetricFn:
    """Recall of the rule p >= threshold. The threshold is fixed, it is not re-picked."""
    def metric(y, p):
        return float((p[y == 1] >= threshold).mean())
    return metric


def bootstrap_models(y, preds: dict, thresholds: dict, n_boot: int = 1000, seed: int = 0,
                     block_ids=None) -> tuple[dict, dict, int]:
    """One set of resamples shared by every model and metric, so differences stay paired.

    preds is {model: p}. thresholds is {model: {target_fpr: threshold}}, picked on validation.
    Metrics are PR AUC and recall at each target FPR with the fixed threshold.
    Returns (estimate, draws, skipped). Both dicts are indexed [model][metric].
    """
    y = np.asarray(y)
    preds = {m: np.asarray(p, dtype=float) for m, p in preds.items()}
    specs = {m: {PR_AUC: average_precision_score,
                 **{recall_metric_name(t): recall_at_threshold(thr)
                    for t, thr in thresholds[m].items()}}
             for m in preds}
    estimate = {m: {k: float(f(y, preds[m])) for k, f in specs[m].items()} for m in preds}
    draws = {m: {k: [] for k in specs[m]} for m in preds}
    rng = np.random.default_rng(seed)
    blocks = _make_blocks(len(y), block_ids)
    skipped = 0
    for _ in range(n_boot):
        idx = _resample_indices(len(y), rng, blocks)
        yb = y[idx]
        if yb.min() == yb.max():
            skipped += 1
            continue
        for m, p in preds.items():
            pb = p[idx]
            for k, f in specs[m].items():
                draws[m][k].append(f(yb, pb))
    if skipped > 0.1 * n_boot:
        raise ValueError(f"{skipped}/{n_boot} bootstrap samples had a single class")
    draws = {m: {k: np.array(v) for k, v in d.items()} for m, d in draws.items()}
    return estimate, draws, skipped


def bootstrap_seeds(y_val, y_test, preds_by_seed: dict, threshold_fn, targets=FPR_TARGETS,
                    n_boot: int = 1000, seed: int = 0, block_ids=None):
    """Bootstrap every model of every training seed on the test split.

    preds_by_seed is {train_seed: {"val": {model: p}, "test": {model: p}}}.
    threshold_fn(y_val, p_val, target_fpr) must use validation data only.
    Returns (long table, draws). draws is {train_seed: {model: {metric: array}}}. The long table
    holds the point estimate of each seed. CIs come from the draws (summarize_seeds).
    """
    rows, all_draws = [], {}
    for sd in sorted(preds_by_seed):
        split = preds_by_seed[sd]
        thr = {m: {t: threshold_fn(y_val, p, t) for t in targets} for m, p in split["val"].items()}
        est, draws, skipped = bootstrap_models(y_test, split["test"], thr, n_boot, seed, block_ids)
        all_draws[sd] = draws
        for m in est:
            for k, e in est[m].items():
                rows.append({"seed": sd, "model": m, "metric": k, "estimate": e,
                             "n_boot": len(draws[m][k]), "skipped": skipped})
    return pd.DataFrame(rows), all_draws


def summarize_seeds(long: pd.DataFrame, draws: dict, ci_alpha: float = 0.05,
                    seed: int = 0) -> pd.DataFrame:
    """Mean and std of the estimate over training seeds, and the two-level CI of the mean.

    seed drives the resampling of the seeds (two_level_means). Pass the bootstrap seed.
    """
    agg = aggregate_seeds(long, ["model", "metric"], ["estimate"])
    agg = agg.rename(columns={"estimate_mean": "mean", "estimate_std": "std"})
    ci = [two_level_ci([draws[sd][r.model][r.metric] for sd in sorted(draws)], ci_alpha, seed)
          for r in agg.itertuples()]
    agg["ci_low"], agg["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    return agg


def pairwise_vs_reference(long: pd.DataFrame, draws: dict, reference: str | None = None,
                          ci_alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Reference minus each other model, mean over seeds, with the two-level CI of that mean.

    The reference defaults to the model with the best mean PR AUC. All models share the same
    resampled days, so the differences are paired. A difference is significant when its CI
    excludes zero.
    """
    pr = long[long.metric == PR_AUC].groupby("model")["estimate"].mean()
    reference = reference or pr.idxmax()
    est = long.groupby(["model", "metric"])["estimate"].mean()
    seeds = sorted(draws)
    rows = []
    for m in draws[seeds[0]]:
        if m == reference:
            continue
        for k in draws[seeds[0]][m]:
            lo, hi = two_level_ci([draws[sd][reference][k] - draws[sd][m][k] for sd in seeds],
                                  ci_alpha, seed)
            rows.append({"reference": reference, "model": m, "metric": k,
                         "diff": float(est[reference, k] - est[m, k]), "ci_low": lo,
                         "ci_high": hi, "n_seeds": len(seeds), "significant": lo > 0 or hi < 0})
    return pd.DataFrame(rows)


def format_summary(summary: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    """Two display tables in one: 'mean ± std' and '[ci_low, ci_high]' per model and metric."""
    f = f"{{:.{digits}f}}"
    out = summary.copy()
    out["mean ± std"] = [f.format(a) + " ± " + f.format(0.0 if pd.isna(b) else b)
                         for a, b in zip(out["mean"], out["std"], strict=True)]
    out["95% CI"] = ["[" + f.format(a) + ", " + f.format(b) + "]"
                     for a, b in zip(out["ci_low"], out["ci_high"], strict=True)]
    return out.pivot(index="model", columns="metric", values=["mean ± std", "95% CI"])



def day_block_rates(y, alert, day_codes, draws) -> tuple[np.ndarray, np.ndarray]:
    """Recall and FPR of a fixed alert set for each day-block resample.

    The alerts come from a threshold fixed on validation, so only the days are resampled.
    day_codes are integers 0..n_days-1 (one per row). draws has shape (n_boot, n_days) and holds
    the resampled day indices. A resample without positives (negatives) gives NaN recall (FPR).
    """
    n = draws.shape[1]   # all days, also when a subset of rows misses some days

    def per_day(mask):
        return np.bincount(day_codes, weights=mask, minlength=n)

    def rate(num, den):
        d = den[draws].sum(axis=1)
        return np.where(d > 0, num[draws].sum(axis=1) / np.maximum(d, 1), np.nan)

    pos, neg = per_day(y == 1), per_day(y == 0)
    return (rate(per_day(alert & (y == 1)), pos), rate(per_day(alert & (y == 0)), neg))
