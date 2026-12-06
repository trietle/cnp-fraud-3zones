"""Summarize the pooled results of one dataset, and optionally a second one, into one table.

Reads <results>/tier1_multiseed/*.csv (written by the pooling scripts), the per-seed metrics of
tier1_seed_*/ and the split fingerprint and parquet files of the data. Writes one CSV with one row
per number: key, value, fmt (the display format) and source (the file the number comes from).
Only the numbers that are reported are written. Mean and std are over seeds (training noise). Lo
and Hi are the 95% two-level bootstrap CI of the mean over seeds (test days and seeds). Each pooled
script writes this CI once per model, and it is joined to every seed row, so put_stats returns it
unchanged. Keys hold letters only, digits are spelled out (gainVsACatBoostKonehundredMean). With
--sparkov the keys of the second dataset start with sparkov.

Output: <results>/tier1_multiseed/results_summary.csv (or --out).

Example:
    uv run python scripts/summarize_results.py --results fraud_baselines_from_github_tuned_t4 \\
        --sparkov sparkov_from_github_tuned_t4 --data-root datasets
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binom

from fraud_exp.evaluation.card_groups import GROUPS, assign_card_status
from fraud_exp.zones import BLOCK_FPR, EXPERT_P_LOW

REPO = Path(__file__).resolve().parents[1]
MODELS = {"logreg_embed": "LogReg", "lightgbm": "LightGBM", "xgboost": "XGBoost",
          "catboost": "CatBoost", "mlp": "MLP", "resnet_attn": "ResNet"}
KWORD = {30: "Kthirty", 50: "Kfifty", 100: "Konehundred", 300: "Kthreehundred",
         500: "Kfivehundred", 1000: "Konethousand"}
FPRWORD = {0.001: "Fprpointone", 0.01: "Fprone"}
BOOSTED = ["catboost", "lightgbm", "xgboost"]
# K grid of Sparkov with the same budget ratio K / validation frauds per day as KWORD on IEEE-CIS
KWORD_EXTRA = {4: "Kfour", 6: "Ksix", 13: "Kthirteen", 39: "Kthirtynine", 65: "Ksixtyfive",
               129: "Konehundredtwentynine"}

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="fraud_baselines_from_github_tuned_t4",
                help="results folder <OUT_ROOT>_<RUN_SUFFIX> that holds tier1_multiseed/")
ap.add_argument("--sparkov", default=None,
                help="results folder of Sparkov. Adds the sparkov keys")
ap.add_argument("--data-root", default=None,
                help="folder that holds <dataset>/processed/ (default: <repo>/datasets)")
ap.add_argument("--out", default=None, help="output CSV (default: <results>/tier1_multiseed/)")
a = ap.parse_args()
DATA = Path(a.data_root) if a.data_root else REPO / "datasets"
R = Path(a.results) / "tier1_multiseed"
OUT = Path(a.out) if a.out else R / "results_summary.csv"

NUM: dict[str, dict] = {}


def put(name: str, value: float, source: str, fmt: str = "{:.3f}") -> None:
    assert name.isalpha(), f"key must hold letters only: {name}"
    assert name not in NUM, f"duplicate key: {name}"
    NUM[name] = {"value": float(value), "fmt": fmt, "source": source}


def put_mean(prefix: str, g: pd.DataFrame, col: str, source: str, fmt: str = "{:.3f}") -> None:
    """Mean over seeds of `col`."""
    put(prefix + "Mean", g[col].mean(), source, fmt)


def put_stats(prefix: str, g: pd.DataFrame, col: str, source: str, fmt: str = "{:.3f}",
              lo: str | None = None, hi: str | None = None) -> None:
    """Mean and std over seeds of `col`. Lo and Hi come from the columns lo and hi, which hold
    the same two-level CI on every seed row."""
    put_mean(prefix, g, col, source, fmt)
    put(prefix + "Std", g[col].std(ddof=1), source, fmt)
    if lo is not None:
        for end, c in (("Lo", lo), ("Hi", hi)):
            # a mean of CI endpoints of single seeds would not be a CI, so only one value is allowed
            assert g[c].nunique(dropna=False) == 1, f"{prefix}{end}: {c} differs across seed rows"
            put(prefix + end, g[c].iloc[0], source, fmt)


def key_of(prefix: str, name: str) -> str:
    """Key with an optional prefix: the first letter of the name is then capitalised."""
    return prefix + name[0].upper() + name[1:] if prefix else name


def put_costs(prefix: str, d: pd.DataFrame, words: dict, src: str) -> None:
    """Cost model with a perfect expert. Against policy A (same K reviews), the three zones cost
    less iff c_fd < (missed amount of A - missed amount of the three zones) / false declines.
    Against policy A= (same flagged set), they cost less iff c_fd / c_r < |B| / false declines.
    Min and max over models of the mean over seeds."""
    d = d.assign(breakeven=(d.missed_amount_policy_a - d.missed_amount)
                 / (d.block_false_per_day * d.n_days),
                 ratio=d.block_per_day / d.block_false_per_day)
    cell = d.groupby(["k", "model"])[["breakeven", "ratio"]].mean()
    for k, kw in words.items():
        put(key_of(prefix, f"costBreakEvenMin{kw}"), cell.breakeven.loc[k].min(), src, "{:.0f}")
        put(key_of(prefix, f"costBreakEvenMax{kw}"), cell.breakeven.loc[k].max(), src, "{:.0f}")
    ratio = cell.ratio.groupby("model").mean()
    put(key_of(prefix, "costRatioMin"), ratio.min(), src, "{:.1f}")
    put(key_of(prefix, "costRatioMax"), ratio.max(), src, "{:.1f}")
    if not prefix:  # the model of the abstract
        put("costRatioXGBoost", ratio["xgboost"], src, "{:.1f}")


def put_rules_common(path: Path, prefix: str) -> pd.DataFrame:
    """threshold_rules.csv (scripts/threshold_rules.py) at a target FPR of 0.1% on the whole test
    set: rulesCells (seed and model cells per rule) and rulesOverStaticLtt (cells of Learn-then-Test
    above the target). Returns these rows."""
    tr = pd.read_csv(path)
    tr = tr[(tr.target_fpr == 0.001) & (tr.window == "all")]
    put(key_of(prefix, "rulesCells"), tr.groupby("rule").size().iloc[0], path.name, "{:.0f}")
    put(key_of(prefix, "rulesOverStaticLtt"), (tr[tr.rule == "static_ltt"].fpr_ratio > 1).sum(),
        path.name, "{:.0f}")
    return tr


def put_ratio_band(pool: pd.DataFrame, prefix: str, src: str) -> None:
    """Whole test set at 0.1% per model: observed ratio, reference band and one-sided p value of the
    mean over seeds (threshold_null_band*_pooled.csv)."""
    px = pool[(pool.target_fpr == 0.001) & (pool.window == "all")].set_index("model")
    for m, w in MODELS.items():
        put(key_of(prefix, f"nullRatio{w}FprpointoneAll"), px.ratio_obs[m], src, "{:.2f}")
        put(key_of(prefix, f"nullBand{w}FprpointoneAllLo"), px.band_lo[m], src, "{:.2f}")
        put(key_of(prefix, f"nullBand{w}FprpointoneAllHi"), px.band_hi[m], src, "{:.2f}")
        put(key_of(prefix, f"nullP{w}FprpointoneAll"), px.p_upper[m], src, "{:.3f}")


def put_thr_error(x: pd.DataFrame, prefix: str, src: str) -> None:
    """Rows at 0.1%: k_val (legitimate validation rows above the threshold), the bootstrap error of
    the threshold (mean over seeds and models) and its value under independence 1 / sqrt(k_val)."""
    assert x.k_val.nunique() == 1, f"{src}: k_val differs between seeds or models"
    put(key_of(prefix, "kValFprpointone"), x.k_val.iloc[0], src, "{:,.0f}")
    put(key_of(prefix, "thrRelSdFprpointone"), x.thr_only_rel_sd.mean(), src, "{:.2f}")
    put(key_of(prefix, "thrRelSdIndepFprpointone"), (x.k_val ** -0.5).mean(), src, "{:.2f}")


def put_boosted_band(pool: pd.DataFrame, prefix: str, src: str) -> pd.DataFrame:
    """Whole test set at 0.1%, boosted trees: range of the observed ratios, mean upper band bound.
    Returns the rows of the boosted trees."""
    b = pool[(pool.target_fpr == 0.001) & (pool.window == "all")].set_index("model").loc[BOOSTED]
    put(key_of(prefix, "nullRatioAllBoostedFprpointoneMin"), b.ratio_obs.min(), src, "{:.2f}")
    put(key_of(prefix, "nullRatioAllBoostedFprpointoneMax"), b.ratio_obs.max(), src, "{:.2f}")
    put(key_of(prefix, "nullBandAllBoostedFprpointoneHiMean"), b.band_hi.mean(), src, "{:.2f}")
    return b


def read_band(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One threshold_null_band*.csv (scripts/threshold_null_band.py) and its _pooled.csv."""
    return pd.read_csv(path), pd.read_csv(path.with_name(path.stem + "_pooled.csv"))


def put_matched_block(path: Path, prefix: str) -> None:
    """Matched Sparkov band on another block of validation days (threshold_null_band.py --val-days):
    legitimate validation rows, the threshold error, and over the boosted trees the range of the
    ratios, the mean upper band bound and the smallest p value."""
    nb, pool = read_band(path)
    x = nb[nb.target_fpr == 0.001]
    put(key_of(prefix, "nullNNegVal"), x.n_neg_val.iloc[0], path.name, "{:,.0f}")
    put_thr_error(x, prefix, path.name)
    b = put_boosted_band(pool, prefix, path.name)
    if prefix == "sparkovMatchedMid":  # the smallest p value over both blocks
        put(key_of(prefix, "nullPAllBoostedFprpointoneMin"), b.p_upper.min(), path.name, "{:.3f}")


def val_fraud_per_day(dataset: str) -> float:
    """Mean number of frauds per calendar day of the validation split."""
    v = pd.read_parquet(DATA / f"{dataset}/processed/val.parquet",
                        columns=["TransactionDT", "isFraud"])
    return float(v.groupby(v.TransactionDT // 86400).isFraud.sum().mean())


def put_block_day(bd: pd.DataFrame, prefix: str, src: str) -> None:
    """Daily automatic declines |B_d| over the full test days (scripts/block_per_day.py). Each number
    is the mean over seeds of a statistic over days. SdDays is the std over days, not over seeds."""
    for m, w in MODELS.items():
        stats = {"block": {"mean": "Mean", "std": "SdDays", "q90": "Qninety", "max": "Max"},
                 "block_false": {"mean": "Mean", "max": "Max"}}
        for cnt, word in (("block", "blockDay"), ("block_false", "blockFalseDay")):
            g = bd[(bd.model == m) & (bd["count"] == cnt)]
            assert len(g) == len(seeds), f"{src}: {m} {cnt} must have one row per seed"
            for st, sw in stats[cnt].items():
                put(key_of(prefix, f"{word}{w}{sw}"), g[st].mean(), src, "{:.1f}")
        g = bd[(bd.model == m) & (bd["count"] == "block_per_1k")]
        put(key_of(prefix, f"blockDayPerThousand{w}Mean"), g["mean"].mean(), src, "{:.1f}")


# --- overall test metrics: PR AUC and recall at a target FPR of 1%
src = "bootstrap_per_seed.csv"
CI_COLS = ["model", "metric", "ci_low", "ci_high"]


def with_pooled_ci(per_seed: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """bootstrap_per_seed rows with the two-level CI of seed_bootstrap_table.csv."""
    return per_seed.merge(table[CI_COLS], on=["model", "metric"])


bp = with_pooled_ci(pd.read_csv(R / src), pd.read_csv(R / "seed_bootstrap_table.csv"))
seeds = sorted(bp.seed.unique())
put("nSeeds", len(seeds), src, "{:.0f}")
put("nBoot", bp.n_boot.min(), src, "{:,.0f}")
for m, w in MODELS.items():
    put_stats(f"prauc{w}", bp[(bp.model == m) & (bp.metric == "pr_auc")], "estimate", src,
              lo="ci_low", hi="ci_high")
    put_stats(f"recallFprone{w}", bp[(bp.model == m) & (bp.metric == "recall@1.0%")],
              "estimate", src, lo="ci_low", hi="ci_high")

# --- data: split sizes, fraud rates and time spans from the fingerprint of the split.
# The runs must have used this split: dataset_id in runs_log.csv equals the fingerprint id.
src = "datasets/ieee-cis/processed/fingerprint.json"
fp = json.loads((DATA / src.removeprefix("datasets/")).read_text())
ids = set(pd.read_csv(Path(a.results) / "runs_log.csv").dataset_id.astype(str))
assert ids == {fp["id"]}, f"runs used dataset_id {ids}, the fingerprint is {fp['id']}"


def put_split(fprint: dict, prefix: str, src: str) -> None:
    """Rows, fraud rate (%) and span in days of each split, and the length of one of four equal
    test windows."""
    for split, w in {"train": "Train", "val": "Val", "test": "Test"}.items():
        s = fprint["splits"][split]
        put(key_of(prefix, f"dataRows{w}"), s["rows"], src, "{:,.0f}")
        put(key_of(prefix, f"dataFraudPct{w}"), 100 * s["fraud_rate"], src, "{:.2f}")
        put(key_of(prefix, f"dataDays{w}"), (s["t_max"] - s["t_min"]) / 86400, src, "{:.1f}")
    put(key_of(prefix, "dataRowsTotal"), sum(s["rows"] for s in fprint["splits"].values()), src,
        "{:,.0f}")
    te = fprint["splits"]["test"]
    put(key_of(prefix, "nWindowSpanDays"), (te["t_max"] - te["t_min"]) / 86400 / 4, src, "{:.1f}")


put_split(fp, "", src)
# per 24 hours of the test span: transactions, frauds, and K = 1000 against both
te = fp["splits"]["test"]
te_days = (te["t_max"] - te["t_min"]) / 86400
te_fraud = round(te["rows"] * te["fraud_rate"])
put("testRowsPerDay", te["rows"] / te_days, src, "{:,.0f}")
put("testFraudPerDay", te_fraud / te_days, src, "{:.0f}")
put("reviewSharePctKonethousand", 100 * 1000 / (te["rows"] / te_days), src, "{:.0f}")
put("capacityPerTestFraudKonethousand", 1000 / (te_fraud / te_days), src, "{:.1f}")

# --- realised FPR / target and recall per test window (four equal windows)
src = "rolling_windows.csv"
rw = pd.read_csv(R / src)


def window(m: str, t: float, win: str) -> pd.DataFrame:
    return rw[(rw.model == m) & (rw.target_fpr == t) & (rw.window == win)]


put_mean("fprRatioCatBoostFprpointoneWfour", window("catboost", 0.001, "W4"), "fpr_ratio", src,
         "{:.2f}")
put_mean("recallWinCatBoostFproneWtwo", window("catboost", 0.01, "W2"), "recall", src)
put_mean("recallWinCatBoostFproneWthree", window("catboost", 0.01, "W3"), "recall", src)
# range over models and windows of the seed means
cell = rw[rw.target_fpr == 0.001].groupby(["model", "window"]).fpr_ratio.mean()
put("fprRatioRangeFprpointoneMin", cell.min(), src, "{:.2f}")
put("fprRatioRangeFprpointoneMax", cell.max(), src, "{:.2f}")
# realised FPR / target on the whole test set, and Platt scaling before the same threshold rule.
# One file per seed. Platt is monotone, so the largest change in FPR and recall should be 0.
src = "tier1_seed_*/metrics/platt_fpr_comparison.csv"
pf = pd.concat([pd.read_csv(Path(a.results) / f"tier1_seed_{sd}/metrics/platt_fpr_comparison.csv")
                .assign(seed=sd) for sd in seeds])
for m in ("lightgbm", "xgboost"):
    put_stats(f"fprRatioAll{MODELS[m]}Fprpointone",
              pf[(pf.model == m) & (pf.target_fpr == 0.001)], "x_target_raw", src, "{:.2f}")
put("plattRows", len(pf), src, "{:.0f}")
put("plattMaxDiff", max((pf.fpr_raw - pf.fpr_platt).abs().max(),
                        (pf.recall_raw - pf.recall_platt).abs().max()), src)

# --- reference band of the realised FPR / target under no shift (scripts/threshold_null_band.py)
src = "threshold_null_band.csv"
nb, pool = read_band(R / src)
put("nullNBoot", nb.n_boot.iloc[0], src, "{:,.0f}")
put("nullNNegVal", nb.n_neg_val.iloc[0], src, "{:,.0f}")
put("nullWindowDays", nb[nb.window != "all"].window_days.mean(), src, "{:.1f}")
put_thr_error(nb[nb.target_fpr == 0.001], "", src)
x = nb[nb.target_fpr == 0.01]
assert x.k_val.nunique() == 1, f"{src}: k_val differs between seeds or models at 1%"
put("kValFprone", x.k_val.iloc[0], src, "{:,.0f}")
# seed cells above their own band, per window at 0.1%
xw = nb[(nb.target_fpr == 0.001) & (nb.window != "all")]
put("nullSeedCellsFprpointone", len(xw), src, "{:.0f}")
put("nullSeedCellsAboveFprpointone", xw.above_band.sum(), src, "{:.0f}")
for m in ("catboost", "xgboost"):
    put(f"nullAbove{MODELS[m]}FprpointoneWfour",
        nb[(nb.model == m) & (nb.target_fpr == 0.001) & (nb.window == "W4")].above_band.sum(),
        src, "{:.0f}")
put("nullAboveXGBoostFproneAll",
    nb[(nb.model == "xgboost") & (nb.target_fpr == 0.01) & (nb.window == "all")].above_band.sum(),
    src, "{:.0f}")
put_ratio_band(pool, "", src)
xg = pool[(pool.model == "xgboost") & (pool.target_fpr == 0.01) & (pool.window == "all")].iloc[0]
put("nullRatioXGBoostFproneAll", xg.ratio_obs, src, "{:.2f}")
put("nullBandXGBoostFproneAllHi", xg.band_hi, src, "{:.2f}")
b = put_boosted_band(pool, "", src)
put("nullBandAllBoostedFprpointoneLoMean", b.band_lo.mean(), src, "{:.2f}")
put("nullBandAllBoostedFprpointoneHiMin", b.band_hi.min(), src, "{:.2f}")
put("nullBandAllBoostedFprpointoneHiMax", b.band_hi.max(), src, "{:.2f}")
put("nullPAllBoostedFprpointoneMin", b.p_upper.min(), src, "{:.3f}")
put("nullPAllBoostedFprpointoneMax", b.p_upper.max(), src, "{:.3f}")

# --- other threshold rules (scripts/threshold_rules.py), target 0.1%. Per rule: range of the seed
# means of the boosted trees, and the seed mean of XGBoost. The static rule on the test days after
# a gap (window "gap") and the length of that gap. lttCount, lttTargetPct and lttReductionPct: the
# count c of Learn-then-Test (ltt_target, delta 0.05) on the legitimate validation rows, c / n0
# and its gap to alpha.
src = "threshold_rules.csv"
n0 = int(nb.n_neg_val.iloc[0])
c = int(binom.ppf(0.05, n0, BLOCK_FPR))
c -= binom.cdf(c, n0, BLOCK_FPR) > 0.05
put("lttCount", c, src, "{:.0f}")
put("lttTargetPct", 100 * c / n0, src, "{:.3f}")
put("lttReductionPct", 100 * (1 - c / n0 / BLOCK_FPR), src, "{:.0f}")
tr_all = pd.read_csv(R / src)
gap = tr_all[(tr_all.target_fpr == 0.001) & (tr_all.rule == "static") & (tr_all.window == "gap")]
ratio = gap[gap.model.isin(BOOSTED)].groupby("model").fpr_ratio.mean()
put("rulesGapRatioMin", ratio.min(), src, "{:.2f}")
put("rulesGapRatioMax", ratio.max(), src, "{:.2f}")
days = tr_all[tr_all.rule == "static"].groupby("window").n_days.first()
put("nGapDays", days["all"] - days["gap"], src, "{:.0f}")
tr = put_rules_common(R / src, "")
RULEWORD = {"static": "Static", "static_ltt": "StaticLtt", "rolling": "Rolling",
            "rolling_ltt": "RollingLtt"}
for rule, rw_ in RULEWORD.items():
    t = tr[tr.rule == rule]
    ratio = t[t.model.isin(BOOSTED)].groupby("model").fpr_ratio.mean()
    put(f"rulesRatio{rw_}Min", ratio.min(), src, "{:.2f}")
    put(f"rulesRatio{rw_}Max", ratio.max(), src, "{:.2f}")
    if rule != "rolling":
        put(f"rulesRecallXGBoost{rw_}", t[t.model == "xgboost"].recall.mean(), src)

# --- three zones against policies A and B at the same K (Table 3 and the text)
src = "review_budget.csv + review_budget_recall_ci.csv"
rb = pd.read_csv(R / "review_budget.csv")
rb["gain"] = rb.recall_cum - rb.recall_policy_a
rci = pd.read_csv(R / "review_budget_recall_ci.csv")
for m, w in MODELS.items():
    b = rb[rb.model == m]
    if m in ("logreg_embed", "xgboost"):
        put_mean(f"recallPolicyB{w}", b[b.k == b.k.min()], "recall_policy_b", src)
    for k, kw in KWORD.items():
        g = b[b.k == k]
        ci = rci[(rci.model == m) & (rci.k == k)].iloc[0]
        put_stats(f"recallThreeZone{w}{kw}", g, "recall_cum", src)
        put_stats(f"gainVsA{w}{kw}", g, "gain", src)
        put(f"gainVsA{w}{kw}Lo", ci.diff_vs_a_low, src)
        put(f"gainVsA{w}{kw}Hi", ci.diff_vs_a_high, src)
put_stats("recallPolicyAXGBoostKthirty", rb[(rb.model == "xgboost") & (rb.k == 30)],
          "recall_policy_a", src)
# largest gain over policy A (seed mean) of any model from K = 300 upwards
put("gainVsAMaxFromKthreehundred",
    rb[rb.k >= 300].groupby(["model", "k"]).gain.mean().max(), src)

# same total alerts: recall equals policy A=, the expert reviews K instead of K + BLOCK rows
src = "review_workload_split.csv"
ws = pd.read_csv(R / src)
put("recallGapEqualTotalMax", (ws.recall_cum - ws.recall_policy_a_equal_total).abs().max(), src)
ws["saved_pct"] = 100 * ws.block_per_day / ws.alerts_per_day
for m in ("logreg_embed", "xgboost"):
    for k in (30, 100, 1000):
        put_mean(f"workSavedPct{MODELS[m]}{KWORD[k]}", ws[(ws.model == m) & (ws.k == k)],
                 "saved_pct", src, "{:.1f}")
# expert who recognises a fraud in WARN with probability p (p = 1 above). The three zones reach
# recall_block + p recall_warn, policy A p recall_policy_a and policy A= p recall_cum, so the three
# zones exceed A= by (1 - p) recall_block. Keys at the lowest p of the grid {0.7, 0.8, 0.9, 1.0}.
src = "review_budget.csv + review_budget_recall_ci.csv"
P_LOW = EXPERT_P_LOW
pb = rb.assign(gap=(1 - P_LOW) * rb.recall_block,
               gain_p=rb.recall_block + P_LOW * (rb.recall_warn - rb.recall_policy_a))
for m in ("logreg_embed", "xgboost"):
    g = pb[pb.model == m]
    put_mean(f"gapEqualTotal{MODELS[m]}Pseven", g[g.k == g.k.min()], "gap", src)
x = pb[pb.model == "xgboost"]
c = rci[rci.model == "xgboost"].set_index("k")
put("gapEqualTotalXGBoostPsevenLo", c.gap_equal_total_p_low_low.loc[c.index.min()], src)
put("gapEqualTotalXGBoostPsevenHi", c.gap_equal_total_p_low_high.loc[c.index.min()], src)
for k in (30, 1000):
    put_mean(f"gainVsAXGBoost{KWORD[k]}Pseven", x[x.k == k], "gain_p", src)
    put(f"gainVsAXGBoost{KWORD[k]}PsevenLo", c.diff_vs_a_p_low_low.loc[k], src)
    put(f"gainVsAXGBoost{KWORD[k]}PsevenHi", c.diff_vs_a_p_low_high.loc[k], src)

# daily automatic declines |B_d| over the full test days (Table 4)
src = "block_per_day_summary.csv"
bd = pd.read_csv(R / src)
assert bd.n_days.nunique() == 1, "every seed and model must use the same full test days"
put("nFullDaysTest", bd.n_days.iloc[0], src, "{:.0f}")
# all test days (the day-block bootstrap resamples them) and the rows of the partial test day that
# also holds validation transactions (left out of the statistics over days)
days = pd.read_csv(R / "block_per_day.csv").drop_duplicates("day")
put("nDaysTest", len(days), "block_per_day.csv", "{:.0f}")
put("nPartialRowsTest", days.rows[~days.full_day].sum(), "block_per_day.csv", "{:,.0f}")
# false declines that the BLOCK target allows on a full test day: target FPR x legitimate rows
legit = (days.rows - days.fraud)[days.full_day]
put("targetFalseBlockPerFullDay", BLOCK_FPR * legit.mean(), "block_per_day.csv", "{:.1f}")
put_block_day(bd, "", src)
g = bd[(bd.model == "xgboost") & (bd["count"] == "block")]
put("blockDayXGBoostMaxToMean", (g["max"] / g["mean"]).mean(), src, "{:.1f}")

# --- card groups at a target FPR of 1% (and PR AUC within a group)
src = "by_card_group.csv + by_card_group_ci.csv"
cg = pd.read_csv(R / "by_card_group.csv")


def group(m: str, gname: str, at_fpr: bool) -> pd.DataFrame:
    g = cg[(cg.model == m) & (cg.group == gname)]
    return g[g.target_fpr == 0.01] if at_fpr else g[g.target_fpr.isna()]


put_mean("groupPraucLogRegKnown", group("logreg_embed", "Known fraud card", False), "pr_auc", src)
for m, gname, gw in [("catboost", "Known fraud card", "Known"),
                     ("lightgbm", "Known fraud card", "Known"),
                     ("resnet_attn", "No uid", "Nouid"), ("xgboost", "No uid", "Nouid")]:
    put_mean(f"groupRecall{MODELS[m]}{gw}", group(m, gname, True), "recall", src)
put_stats("groupRecallLogRegKnown", group("logreg_embed", "Known fraud card", True), "recall", src)
put_stats("groupRecallXGBoostNew", group("xgboost", "New card", True), "recall", src)

# --- rank agreement of overall recall and new-card recall in the daily top K
src = "rank_agreement.csv"
ra = pd.read_csv(R / src).set_index("k")
for k in (50, 1000):
    put(f"rho{KWORD[k]}", ra.rho.loc[k], src, "{:.2f}")

# --- PR AUC of every model against the best one (paired two-level bootstrap of the mean)
src = "pairwise_significance.csv"
pw = pd.read_csv(R / src)
pw = pw[pw.metric == "pr_auc"].set_index("model")
for m in ("catboost", "lightgbm", "logreg_embed", "mlp"):
    put(f"prDiff{MODELS[m]}", pw.loc[m, "diff"], src)
for m in ("catboost", "lightgbm"):
    put(f"prDiff{MODELS[m]}Lo", pw.loc[m, "ci_low"], src)
    put(f"prDiff{MODELS[m]}Hi", pw.loc[m, "ci_high"], src)

# --- recall by amount, and the FPR (in %) and precision of BLOCK plus WARN
src = "review_budget.csv"
for k in (30, 1000):
    put_mean(f"recallAmountXGBoost{KWORD[k]}", rb[(rb.model == "xgboost") & (rb.k == k)],
             "recall_amount", src)
cell = rb.groupby(["k", "model"])[["recall_cum", "recall_amount", "fpr_cum"]].mean()
gap = (cell.recall_cum - cell.recall_amount).loc[30]
put("recallAmountGapKthirtyMin", gap.min(), src)
put("recallAmountGapKthirtyMax", gap.max(), src)
for k in (30, 100):
    put(f"fprCumPctMin{KWORD[k]}", 100 * cell.fpr_cum.loc[k].min(), src, "{:.1f}")
    put(f"fprCumPctMax{KWORD[k]}", 100 * cell.fpr_cum.loc[k].max(), src, "{:.1f}")
for m in ("logreg_embed", "xgboost"):
    put_mean(f"precisionCum{MODELS[m]}Kthirty", rb[(rb.model == m) & (rb.k == 30)],
             "precision_cum", src)
put_costs("", rb, {30: "Kthirty", 100: "Konehundred"}, src)

# --- a fixed WARN threshold, one WARN per card, card precision at K
src = "fixed_warn_threshold.csv"
fw = pd.read_csv(R / src)
g = fw[(fw.model == "xgboost") & (fw.k == 30)]
put_mean("fixedRatioXGBoostKthirty", g, "ratio_mean", src, "{:.2f}")
put_mean("fixedRatioMaxXGBoostKthirty", g, "ratio_max", src, "{:.2f}")
fm = (100 * fw.days_over_k).groupby([fw.model, fw.k]).mean()
put("fixedDaysOverPctMin", fm.min(), src, "{:.0f}")
put("fixedDaysOverPctMax", fm.max(), src, "{:.0f}")
src = "one_warn_per_card.csv"
oc = pd.read_csv(R / src)
for rule, rw_ in {"top K per day": "Topk", "one WARN per card and day": "Onecard"}.items():
    put_mean(f"recallCardDay{rw_}XGBoostKonehundred",
             oc[(oc.model == "xgboost") & (oc.k == 100) & (oc.rule == rule)], "recall_card_day",
             src)
src = "card_precision.csv"
cp = pd.read_csv(R / src)
for m in ("logreg_embed", "xgboost"):
    put(f"cp{MODELS[m]}KthirtyMean", cp[(cp.model == m) & (cp.k == 30)].iloc[0].cp_mean, src)

# --- budget ratio = K / validation frauds per day
src = "datasets/*/processed/val.parquet"
f_ieee = val_fraud_per_day("ieee-cis")
put("valFraudPerDay", f_ieee, src, "{:.2f}")
for k, kw in KWORD.items():
    put(f"budgetRatio{kw}", k / f_ieee, src, "{:.2f}")

# --- Sparkov, the second dataset: every key starts with sparkov
if a.sparkov:
    S = Path(a.sparkov) / "tier1_multiseed"

    def sp(name: str) -> str:
        return key_of("sparkov", name)

    sbp = pd.read_csv(S / "bootstrap_per_seed.csv")
    assert sorted(sbp.seed.unique()) == seeds, "Sparkov and IEEE-CIS must use the same seeds"

    src = "datasets/sparkov/processed/fingerprint.json"
    sfp = json.loads((DATA / src.removeprefix("datasets/")).read_text())
    ids = set(pd.read_csv(Path(a.sparkov) / "runs_log.csv").dataset_id.astype(str))
    assert ids == {sfp["id"]}, f"Sparkov runs used dataset_id {ids}, fingerprint {sfp['id']}"
    put_split(sfp, "sparkov", src)
    # cards and new-card rows of the Sparkov test set, counted from the split itself
    src = "datasets/sparkov/processed/*.parquet + card_groups.assign_card_status"
    tr_, va_, te_ = (pd.read_parquet(DATA / f"sparkov/processed/{x}.parquet")
                     for x in ("train", "val", "test"))
    put(sp("nCards"), pd.concat([tr_.card1, va_.card1, te_.card1]).nunique(), src, "{:,.0f}")
    status = assign_card_status(tr_, va_, te_, te_.isFraud.to_numpy())
    put(sp("groupRowsNew"), pd.Series(status).isin(GROUPS["New card"]).sum(), src, "{:,.0f}")

    # Sparkov reference band: original split, then validation and windows matched to IEEE-CIS
    src = "sparkov: threshold_null_band.csv"
    nb, pool = read_band(S / "threshold_null_band.csv")
    put(sp("nullNValDays"), nb.n_val_days.iloc[0], src, "{:.0f}")
    put(sp("nullWindowDays"), nb[nb.window != "all"].window_days.mean(), src, "{:.1f}")
    x = nb[nb.target_fpr == 0.001]
    assert x.k_val.nunique() == 1, f"{src}: k_val differs between seeds or models"
    put(sp("kValFprpointone"), x.k_val.iloc[0], src, "{:,.0f}")
    put_ratio_band(pool, "sparkov", src)

    pre, path = "sparkovMatched", S / "threshold_null_band_matched.csv"
    src = f"sparkov: {path.name}"
    nb, pool = read_band(path)
    put(key_of(pre, "nullNValDays"), nb.n_val_days.iloc[0], src, "{:.0f}")
    put(key_of(pre, "nullNNegVal"), nb.n_neg_val.iloc[0], src, "{:,.0f}")
    wins = nb[nb.window != "all"]
    put(key_of(pre, "nullNWindows"), wins.window.nunique(), src, "{:.0f}")
    put(key_of(pre, "nullWindowDays"), wins.window_days.mean(), src, "{:.1f}")
    # --window-days drops the remainder at the end, so "all" covers only the full windows
    put(key_of(pre, "nullAllDays"), nb[nb.window == "all"].window_days.mean(), src, "{:.1f}")
    put_thr_error(nb[nb.target_fpr == 0.001], pre, src)
    put_ratio_band(pool, pre, src)
    b = put_boosted_band(pool, pre, src)
    put(key_of(pre, "nullBandAllBoostedFprpointoneLoMean"), b.band_lo.mean(), src, "{:.2f}")
    for m in ("lightgbm", "xgboost"):  # seeds above their band in W3 at 1%
        g = nb[(nb.model == m) & (nb.target_fpr == 0.01) & (nb.window == "W3")]
        put(key_of(pre, f"nullAbove{MODELS[m]}FproneWthree"), g.above_band.sum(), src, "{:.0f}")
    put_matched_block(S / "threshold_null_band_matched_early.csv", "sparkovMatchedEarly")
    put_matched_block(S / "threshold_null_band_matched_mid.csv", "sparkovMatchedMid")
    put_rules_common(S / "threshold_rules.csv", "sparkov")

    # Sparkov: realised FPR / target per test window. Window intervals (two-level CI of the mean
    # over seeds) that do not contain the target, and the range of the seed means.
    src = "sparkov: rolling_windows.csv + rolling_windows_ci.csv"
    srw = pd.read_csv(S / "rolling_windows.csv").merge(
        pd.read_csv(S / "rolling_windows_ci.csv"), on=["model", "target_fpr", "window"])
    cell = srw.groupby(["target_fpr", "model", "window"])[["fpr_ratio_lo", "fpr_ratio_hi"]].mean()
    put(sp("nWindowCells"), len(cell.loc[0.001]), src, "{:.0f}")
    for t, fpw in FPRWORD.items():
        c_ = cell.loc[t]
        put(sp(f"nWindowsExclOne{fpw}"), ((c_.fpr_ratio_lo > 1) | (c_.fpr_ratio_hi < 1)).sum(),
            src, "{:.0f}")
    cell = srw[srw.target_fpr == 0.001].groupby(["model", "window"]).fpr_ratio.mean()
    put(sp("fprRatioRangeFprpointoneMin"), cell.min(), src, "{:.2f}")
    put(sp("fprRatioRangeFprpointoneMax"), cell.max(), src, "{:.2f}")

    # Sparkov: the supplementary K grid at the same budget ratio as IEEE-CIS
    srb = pd.read_csv(S / "review_budget.csv")
    xrb = pd.read_csv(S / "review_budget_extra_k.csv")
    assert sorted(xrb.k.unique()) == list(KWORD_EXTRA), "supplementary K grid differs"
    src = "sparkov: review_budget_extra_k.csv"
    xrb["gain"] = xrb.recall_cum - xrb.recall_policy_a
    put_mean(sp("recallThreeZoneXGBoostKfour"), xrb[(xrb.model == "xgboost") & (xrb.k == 4)],
             "recall_cum", src)
    put_stats(sp("gainVsALightGBMKfour"), xrb[(xrb.model == "lightgbm") & (xrb.k == 4)], "gain",
              src)
    put_mean(sp("recallAmountXGBoostKfour"), xrb[(xrb.model == "xgboost") & (xrb.k == 4)],
             "recall_amount", src)
    put_costs("sparkov", xrb, {4: "Kfour", 13: "Kthirteen"}, src)
    put(sp("gainVsAMaxFromKthirtynine"),
        xrb[xrb.k >= 39].groupby(["model", "k"]).gain.mean().max(), src)
    both = pd.concat([srb, xrb])
    put(sp("recallGapEqualTotalMax"),
        (both.recall_cum - both.recall_policy_a_equal_total).abs().max(),
        "sparkov: review_budget.csv + review_budget_extra_k.csv")

    src = "sparkov: block_per_day_summary.csv"
    sbd = pd.read_csv(S / "block_per_day_summary.csv")
    assert sbd.n_days.nunique() == 1, "every seed and model must use the same full test days"
    put(sp("nFullDaysTest"), sbd.n_days.iloc[0], src, "{:.0f}")
    put(sp("nDaysTest"), pd.read_csv(S / "block_per_day.csv").day.nunique(),
        "sparkov: block_per_day.csv", "{:.0f}")
    put_block_day(sbd, "sparkov", src)

    # budget ratio of Sparkov. The supplementary grid follows from the ratio to IEEE-CIS.
    src = "datasets/*/processed/val.parquet"
    f_spk = val_fraud_per_day("sparkov")
    put(sp("valFraudPerDay"), f_spk, src, "{:.2f}")
    assert [round(k * f_spk / f_ieee) for k in KWORD] == list(KWORD_EXTRA), \
        "the supplementary grid is not the main grid times the ratio of validation frauds per day"


OUT.parent.mkdir(parents=True, exist_ok=True)
# 17 significant digits keep every float exact when the CSV is read back
pd.DataFrame([{"key": k, **v} for k, v in NUM.items()]).to_csv(OUT, index=False,
                                                                float_format="%.17g")
print(f"[OK] {len(NUM)} numbers from {R}" + (f" and {a.sparkov}" if a.sparkov else ""))
print(f"[OK] wrote {OUT}")
