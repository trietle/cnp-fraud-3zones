"""Stability of the explanations across training seeds.

Part 1 reads xai_attributions.npz of each seed (written by xai_sample.py). Every seed explains the
same test rows, so differences between seeds come from training only. For each model the global
importance of each seed is compared pair by pair (Spearman and top 20 Jaccard). The split half
values of xai_metrics.csv are the reference level inside one seed.
Part 2 reads xai_warn_metrics.csv and xai_warn_importance.npz of each seed (written by
xai_warn.py) and compares the WARN sample with the random control.
Writes to <OUT_ROOT>_<suffix>/tier1_multiseed/. No model is trained.

Example: uv run python scripts/xai_seeds.py --seeds 95 96 97 98 99
"""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fraud_exp.experiments.layout import agg_dir, drive_root

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[95, 96, 97, 98, 99])
ap.add_argument("--out-root", default=None, help="OUT_ROOT of the layout (env OUT_ROOT)")
ap.add_argument("--run-suffix", default=None, help="RUN_SUFFIX of the layout (env RUN_SUFFIX)")
a = ap.parse_args()
root, agg = drive_root(a.out_root, a.run_suffix), agg_dir(a.out_root, a.run_suffix)
TOP_K, MIN_COMMON_ROWS = 20, 20


def mean_std(s):
    s = s.dropna()
    if s.empty:
        return "n/a"
    return f"{s.mean():.3f} ± {s.std(ddof=1) if len(s) > 1 else float('nan'):.3f}"


def top(v, k=TOP_K):
    return set(np.argsort(-v)[:k])


# Part 1. Explanations of the fixed test sample
xai = {}
for sd in a.seeds:
    f = root / f"tier1_seed_{sd}" / "metrics" / "xai_attributions.npz"
    if not f.exists():
        print(f"seed {sd}: no {f.name}, skipped. Run scripts/xai_sample.py for this seed")
        continue
    z = np.load(f)
    if "split" not in z.files or str(z["split"]) != "test":
        print(f"seed {sd}: {f.name} was not computed on test, skipped")
        continue
    xai[sd] = {"rows": z["rows"],
               **{k[:-len("_attr")]: z[k] for k in z.files if k.endswith("_attr")}}
if len(xai) >= 2:
    rows0 = next(iter(xai.values()))["rows"]
    if not all(np.array_equal(v["rows"], rows0) for v in xai.values()):
        print("Warning: the seeds explain different rows. Check XAI_ROW_SEED.")
    models = sorted(set.intersection(*[set(v) - {"rows"} for v in xai.values()]))
    assert len({xai[sd][models[0]].shape[1] for sd in xai}) == 1, "Feature counts differ"
    print("seeds used:", sorted(xai), "| models:", models)
    if len(xai) < 3:
        print("Warning: fewer than 3 seeds. Few pairs, the std is not reliable.")

    pairs = []
    for m in models:
        imp = {sd: np.abs(v[m]).mean(axis=0) for sd, v in xai.items()}
        for x, y in combinations(sorted(imp), 2):
            ta, tb = top(imp[x]), top(imp[y])
            _, ia, ib = np.intersect1d(xai[x]["rows"], xai[y]["rows"], return_indices=True)
            row_rho = np.nan
            if len(ia) >= MIN_COMMON_ROWS:
                rho = [spearmanr(np.abs(xai[x][m][i]), np.abs(xai[y][m][j])).statistic
                       for i, j in zip(ia, ib, strict=True)]
                row_rho = float(np.nanmean(rho))
            pairs.append(dict(model=m, seed_a=x, seed_b=y,
                              spearman=float(spearmanr(imp[x], imp[y]).statistic),
                              jaccard_top20=len(ta & tb) / len(ta | tb),
                              common_rows=len(ia), row_spearman=row_rho))
    pairs = pd.DataFrame(pairs)

    half = []     # reference level: split half stability inside each seed
    for sd in xai:
        f = root / f"tier1_seed_{sd}" / "metrics" / "xai_metrics.csv"
        if f.exists():
            half.append(pd.read_csv(f, index_col="model")[
                ["stability_spearman", "stability_top20_jaccard"]])
    half = pd.concat(half).groupby(level=0).mean() if half else pd.DataFrame()

    g = pairs.groupby("model")
    table = pd.DataFrame({
        "spearman": g["spearman"].apply(mean_std),
        "jaccard_top20": g["jaccard_top20"].apply(mean_std),
        "row_spearman": g["row_spearman"].apply(mean_std),
        "common_rows (mean)": g["common_rows"].mean().round(0), "n_pairs": g.size()})
    if not half.empty:
        table["split_half_spearman"] = half["stability_spearman"].round(3)
        table["split_half_jaccard"] = half["stability_top20_jaccard"].round(3)
    table = table.loc[models]
    pairs.to_csv(agg / "xai_seed_stability_pairs.csv", index=False)
    table.to_csv(agg / "xai_seed_stability.csv")
    print("\nBetween seeds: mean ± std over seed pairs. Higher is more stable.")
    print("If the stability between seeds is far below the split half value, the difference "
          "comes from training and not only from the sampling of rows.")
    print(table.to_string())
else:
    print("Part 1 needs at least 2 seeds with xai_attributions.npz.")

# Part 2. WARN sample against random rows
XW_COLS = ["fraud_rate", "faithfulness_gain", "faithfulness_gain_marginal", "comprehensiveness",
           "sufficiency", "stability_spearman", "stability_top20_jaccard", "features_for_80pct"]
xw_tabs, xw_imps = [], {}
for sd in a.seeds:
    d_ = root / f"tier1_seed_{sd}" / "metrics"
    f_, g_ = d_ / "xai_warn_metrics.csv", d_ / "xai_warn_importance.npz"
    if not (f_.exists() and g_.exists()):
        print(f"seed {sd}: no WARN XAI result, skipped")
        continue
    xw_tabs.append(pd.read_csv(f_).assign(seed=sd))
    xw_imps[sd] = dict(np.load(g_))
if len(xw_tabs) < 2:
    raise SystemExit("Part 2 needs at least 2 seeds with xai_warn_metrics.csv.")
xw_all = pd.concat(xw_tabs, ignore_index=True)
xw_all.to_csv(agg / "xai_warn_by_seed.csv", index=False)
print("\nseeds used:", sorted(xw_imps))

g_ = xw_all.groupby(["model", "sample"])[XW_COLS].agg(["mean", "std"])
print("\nXAI metrics on the WARN sample and on random rows (mean ± std over seeds)")
print(pd.DataFrame({c: g_[c]["mean"].map("{:.3f}".format) + " ± "
                    + g_[c]["std"].fillna(0).map("{:.3f}".format) for c in XW_COLS}).to_string())

wide = xw_all.pivot_table(index=["model", "seed"], columns="sample", values=XW_COLS)
diff = pd.DataFrame({c: wide[(c, "warn")] - wide[(c, "random")] for c in XW_COLS})
dg = diff.groupby("model").agg(["mean", "std"])
print("\nWARN minus random rows, same model and seed (mean ± std over seeds)")
print(pd.DataFrame({c: dg[c]["mean"].map("{:+.3f}".format) + " ± "
                    + dg[c]["std"].fillna(0).map("{:.3f}".format) for c in XW_COLS}).to_string())

pr = []
for key in sorted(set.intersection(*[set(v) for v in xw_imps.values()]) - {"k", "row_seed"}):
    for x, y in combinations(sorted(xw_imps), 2):
        ia, ib = xw_imps[x][key], xw_imps[y][key]
        pr.append(dict(model=key.split("__")[0], sample=key.split("__")[1], seed_a=x, seed_b=y,
                       spearman=float(spearmanr(ia, ib).statistic),
                       jaccard_top20=len(top(ia) & top(ib)) / len(top(ia) | top(ib))))
pr = pd.DataFrame(pr)
pr.to_csv(agg / "xai_warn_seed_agreement.csv", index=False)
pg = pr.groupby(["model", "sample"])[["spearman", "jaccard_top20"]].agg(["mean", "std"])
print(f"\nAgreement of the global importance between seeds ({len(xw_imps)} seeds, "
      "mean ± std over seed pairs)")
print(pd.DataFrame({c: pg[c]["mean"].map("{:.3f}".format) + " ± "
                    + pg[c]["std"].fillna(0).map("{:.3f}".format)
                    for c in ["spearman", "jaccard_top20"]}).to_string())
print(f"\nFiles in {agg}")
