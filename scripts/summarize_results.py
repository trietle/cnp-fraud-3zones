"""Summarize the pooled results of one dataset, and optionally a second one, into one table.

Reads <results>/tier1_multiseed/*.csv (written by the pooling scripts), the per-seed metrics of
tier1_seed_*/ and the split fingerprint and parquet files of the data. Writes one CSV with one row
per number: key, value, fmt (the display format) and source (the file the number comes from).
Mean and std are over seeds (training noise). Lo and Hi are the 95% two-level bootstrap CI of the
mean over seeds (test days and seeds). Each pooled script writes this CI once per model, and it is
joined to every seed row, so put_stats returns it unchanged. Keys hold letters only, digits are
spelled out (gainVsACatBoostKonehundredMean). With --sparkov the keys of the second dataset start
with sparkov.

Output: <results>/tier1_multiseed/results_summary.csv (or --out).

Example:
    uv run python scripts/summarize_results.py --results fraud_baselines_from_github_tuned_t4 \\
        --sparkov sparkov_from_github_tuned_t4 --data-root datasets
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from fraud_exp.evaluation.card_groups import EXPECTED, GROUPS, assign_card_status
from fraud_exp.zones import BLOCK_FPR

REPO = Path(__file__).resolve().parents[1]
MODELS = {"logreg_embed": "LogReg", "lightgbm": "LightGBM", "xgboost": "XGBoost",
          "catboost": "CatBoost", "mlp": "MLP", "resnet_attn": "ResNet"}
KWORD = {30: "Kthirty", 50: "Kfifty", 100: "Konehundred", 300: "Kthreehundred",
         500: "Kfivehundred", 1000: "Konethousand"}
FPRWORD = {0.001: "Fprpointone", 0.005: "Fprpointfive", 0.01: "Fprone", 0.05: "Fprfive"}
FPRMETRIC = {0.001: "recall@0.1%", 0.005: "recall@0.5%", 0.01: "recall@1.0%",
             0.05: "recall@5.0%"}
WWORD = {"W1": "Wone", "W2": "Wtwo", "W3": "Wthree", "W4": "Wfour"}
# windows of the reference band files: up to nine fixed-length windows, and the whole test set
BANDWORD = {**WWORD, "W5": "Wfive", "W6": "Wsix", "W7": "Wseven", "W8": "Weight", "W9": "Wnine",
            "all": "All"}
BOOSTED = ["catboost", "lightgbm", "xgboost"]
GWORD = {"Known fraud card": "Known", "Seen, no fraud": "Seen", "New card": "New",
         "No uid": "Nouid"}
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


def put_stats(prefix: str, g: pd.DataFrame, col: str, source: str, fmt: str = "{:.3f}",
              lo: str | None = None, hi: str | None = None) -> None:
    """Mean and std over seeds of `col`. Lo and Hi come from the columns lo and hi, which hold
    the same two-level CI on every seed row."""
    put(prefix + "Mean", g[col].mean(), source, fmt)
    put(prefix + "Std", g[col].std(ddof=1), source, fmt)
    if lo is not None:
        for end, c in (("Lo", lo), ("Hi", hi)):
            # a mean of CI endpoints of single seeds would not be a CI, so only one value is allowed
            assert g[c].nunique(dropna=False) == 1, f"{prefix}{end}: {c} differs across seed rows"
            put(prefix + end, g[c].iloc[0], source, fmt)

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


def key_of(prefix: str, name: str) -> str:
    """Key with an optional prefix: the first letter of the name is then capitalised."""
    return prefix + name[0].upper() + name[1:] if prefix else name


RULEWORD = {"static": "Static", "static_ltt": "StaticLtt", "rolling": "Rolling",
            "rolling_ltt": "RollingLtt"}


def put_rules(path: Path, prefix: str) -> None:
    """Keys of threshold_rules.csv (scripts/threshold_rules.py) at a target FPR of 0.1%, whole test.

    Per rule: rulesRatio Min and Max (range of the seed means of the boosted trees), rulesOver (seed
    and model cells above the target, all models), rulesRecallXGBoost (seed mean). rulesCells is the
    number of seed and model cells. rulesGapRatio Min and Max: the static rule on the test days
    after a gap (window "gap"), and nGapDays the length of that gap.
    """
    src = path.name
    tr = pd.read_csv(path)
    gap = tr[(tr.target_fpr == 0.001) & (tr.rule == "static") & (tr.window == "gap")]
    ratio = gap[gap.model.isin(BOOSTED)].groupby("model").fpr_ratio.mean()
    put(key_of(prefix, "rulesGapRatioMin"), ratio.min(), src, "{:.2f}")
    put(key_of(prefix, "rulesGapRatioMax"), ratio.max(), src, "{:.2f}")
    days = tr[tr.rule == "static"].groupby("window").n_days.first()
    put(key_of(prefix, "nGapDays"), days["all"] - days["gap"], src, "{:.0f}")
    tr = tr[(tr.target_fpr == 0.001) & (tr.window == "all")]
    put(key_of(prefix, "rulesCells"), tr.groupby("rule").size().iloc[0], src, "{:.0f}")
    for rule, rw in RULEWORD.items():
        t = tr[tr.rule == rule]
        ratio = t[t.model.isin(BOOSTED)].groupby("model").fpr_ratio.mean()
        put(key_of(prefix, f"rulesRatio{rw}Min"), ratio.min(), src, "{:.2f}")
        put(key_of(prefix, f"rulesRatio{rw}Max"), ratio.max(), src, "{:.2f}")
        put(key_of(prefix, f"rulesOver{rw}"), (t.fpr_ratio > 1).sum(), src, "{:.0f}")
        put(key_of(prefix, f"rulesRecallXGBoost{rw}"),
            t[t.model == "xgboost"].recall.mean(), src)


def put_null_band(path: Path, prefix: str) -> None:
    """Keys of one threshold_null_band*.csv (scripts/threshold_null_band.py), targets 0.1% and 1%.

    Whole test set per model: nullRatio (mean over seeds), nullBand Lo and Hi and nullP (band and
    one-sided p value of the mean over seeds, threshold_null_band*_pooled.csv). Every window per
    model: nullAbove, the number of seeds above their own band.
    """
    src = path.name
    nb = pd.read_csv(path)
    pool = pd.read_csv(path.with_name(path.stem + "_pooled.csv"))

    def k(name: str) -> str:
        return key_of(prefix, name)

    assert nb.n_boot.nunique() == 1 and nb.n_val_days.nunique() == 1
    put(k("nullNBoot"), nb.n_boot.iloc[0], src, "{:,.0f}")
    put(k("nullNValDays"), nb.n_val_days.iloc[0], src, "{:.0f}")
    put(k("nullNNegVal"), nb.n_neg_val.iloc[0], src, "{:,.0f}")
    wins = nb[nb.window != "all"]
    put(k("nullNWindows"), wins.window.nunique(), src, "{:.0f}")
    put(k("nullWindowDays"), wins.window_days.mean(), src, "{:.1f}")
    for t, fpw in FPRWORD.items():
        x = nb[nb.target_fpr == t]
        if x.empty:
            continue
        assert x.k_val.nunique() == 1, f"{src}: k_val differs between seeds or models at {t}"
        put(k(f"kVal{fpw}"), x.k_val.iloc[0], src, "{:,.0f}")
        put(k(f"thrRelSd{fpw}"), x.thr_only_rel_sd.mean(), src, "{:.2f}")
        put(k(f"thrRelSdIndep{fpw}"), (x.k_val ** -0.5).mean(), src, "{:.2f}")
        xw = x[x.window != "all"]
        put(k(f"nullSeedCells{fpw}"), len(xw), src, "{:.0f}")
        put(k(f"nullSeedCellsAbove{fpw}"), xw.above_band.sum(), src, "{:.0f}")
        px = pool[(pool.target_fpr == t) & (pool.window == "all")].set_index("model")
        for m, w in MODELS.items():
            put(k(f"nullRatio{w}{fpw}All"), px.ratio_obs[m], src, "{:.2f}")
            put(k(f"nullBand{w}{fpw}AllLo"), px.band_lo[m], src, "{:.2f}")
            put(k(f"nullBand{w}{fpw}AllHi"), px.band_hi[m], src, "{:.2f}")
            put(k(f"nullP{w}{fpw}All"), px.p_upper[m], src, "{:.3f}")
            for win, g in x[x.model == m].groupby("window"):
                put(k(f"nullAbove{w}{fpw}{BANDWORD[win]}"), g.above_band.sum(), src, "{:.0f}")
        # whole test set, boosted trees: range of the ratios and p values, mean of the band bounds
        b = px.loc[BOOSTED].rename(columns={"ratio_obs": "r", "band_lo": "lo", "band_hi": "hi",
                                            "p_upper": "p"})
        put(k(f"nullRatioAllBoosted{fpw}Min"), b.r.min(), src, "{:.2f}")
        put(k(f"nullRatioAllBoosted{fpw}Max"), b.r.max(), src, "{:.2f}")
        put(k(f"nullBandAllBoosted{fpw}LoMean"), b.lo.mean(), src, "{:.2f}")
        put(k(f"nullBandAllBoosted{fpw}HiMean"), b.hi.mean(), src, "{:.2f}")
        put(k(f"nullPAllBoosted{fpw}Min"), b.p.min(), src, "{:.3f}")
        put(k(f"nullPAllBoosted{fpw}Max"), b.p.max(), src, "{:.3f}")


# --- overall test metrics: PR AUC and recall at target FPR
src = "bootstrap_per_seed.csv"
CI_COLS = ["model", "metric", "ci_low", "ci_high"]


def with_pooled_ci(per_seed: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """bootstrap_per_seed rows with the two-level CI of seed_bootstrap_table.csv."""
    return per_seed.merge(table[CI_COLS], on=["model", "metric"])


bp = with_pooled_ci(pd.read_csv(R / src), pd.read_csv(R / "seed_bootstrap_table.csv"))
seeds = sorted(bp.seed.unique())
put("nSeeds", len(seeds), src, "{:.0f}")
put("nBoot", bp.n_boot.min(), src, "{:,.0f}")

# --- data: split sizes, fraud rates and time spans from the fingerprint of the split.
# The runs must have used this split: dataset_id in runs_log.csv equals the fingerprint id.
src = "datasets/ieee-cis/processed/fingerprint.json"
fp = json.loads((DATA / src.removeprefix("datasets/")).read_text())
ids = set(pd.read_csv(Path(a.results) / "runs_log.csv").dataset_id.astype(str))
assert ids == {fp["id"]}, f"runs used dataset_id {ids}, the fingerprint is {fp['id']}"
for split, w in {"train": "Train", "val": "Val", "test": "Test"}.items():
    s = fp["splits"][split]
    put(f"dataRows{w}", s["rows"], src, "{:,.0f}")
    put(f"dataFraudPct{w}", 100 * s["fraud_rate"], src, "{:.2f}")
    put(f"dataDays{w}", (s["t_max"] - s["t_min"]) / 86400, src, "{:.1f}")
put("dataRowsTotal", sum(s["rows"] for s in fp["splits"].values()), src, "{:,.0f}")
# per day of the test span: transactions, frauds, and the false declines that FPR 0.1% allows
te = fp["splits"]["test"]
te_days = (te["t_max"] - te["t_min"]) / 86400
te_fraud = round(te["rows"] * te["fraud_rate"])
put("testRowsPerDay", te["rows"] / te_days, src, "{:,.0f}")
put("testFraudPerDay", te_fraud / te_days, src, "{:.0f}")
put("targetFalseBlockPerDay", 0.001 * (te["rows"] - te_fraud) / te_days, src, "{:.1f}")
put("newFraudPerDay", EXPECTED["new uid"][1] / te_days, src + " + card_groups.EXPECTED", "{:.0f}")
# each capacity K as a share of the test transactions per day and as a multiple of the test frauds
for k, kw in KWORD.items():
    put(f"reviewSharePct{kw}", 100 * k / (te["rows"] / te_days), src, "{:.0f}")
    put(f"capacityPerTestFraud{kw}", k / (te_fraud / te_days), src, "{:.1f}")
put("nWindowSpanDays",(fp["splits"]["test"]["t_max"] - fp["splits"]["test"]["t_min"])
    / 86400 / 4, src, "{:.1f}")
# Overall test metrics come from bootstrap_per_seed.csv (bp), not from the fingerprint above.
src = "bootstrap_per_seed.csv"
for m, w in MODELS.items():
    put_stats(f"prauc{w}", bp[(bp.model == m) & (bp.metric == "pr_auc")], "estimate", src,
              lo="ci_low", hi="ci_high")
    for t, fw in FPRWORD.items():
        put_stats(f"recall{fw}{w}", bp[(bp.model == m) & (bp.metric == FPRMETRIC[t])],
                  "estimate", src, lo="ci_low", hi="ci_high")

# --- realised FPR / target and recall per test window
src = "rolling_windows.csv + rolling_windows_ci.csv"
rw = pd.read_csv(R / "rolling_windows.csv").merge(
    pd.read_csv(R / "rolling_windows_ci.csv"), on=["model", "target_fpr", "window"])
for m, w in MODELS.items():
    for t, fw in FPRWORD.items():
        for win, ww in WWORD.items():
            g = rw[(rw.model == m) & (rw.target_fpr == t) & (rw.window == win)]
            put_stats(f"fprRatio{w}{fw}{ww}", g, "fpr_ratio", src, "{:.2f}",
                      lo="fpr_ratio_lo", hi="fpr_ratio_hi")
            put_stats(f"recallWin{w}{fw}{ww}", g, "recall", src, lo="recall_lo", hi="recall_hi")
# realised FPR / target on the whole test set, and Platt scaling before the same threshold rule.
# One file per seed. Platt is monotone, so the largest change in FPR and recall should be 0.
src = "tier1_seed_*/metrics/platt_fpr_comparison.csv"
pf = pd.concat([pd.read_csv(Path(a.results) / f"tier1_seed_{sd}/metrics/platt_fpr_comparison.csv")
                .assign(seed=sd) for sd in seeds])
for m, w in MODELS.items():
    for t, fw in FPRWORD.items():
        put_stats(f"fprRatioAll{w}{fw}", pf[(pf.model == m) & (pf.target_fpr == t)],
                  "x_target_raw", src, "{:.2f}")
put("plattRows", len(pf), src, "{:.0f}")
put("plattMaxDiff", max((pf.fpr_raw - pf.fpr_platt).abs().max(),
                        (pf.recall_raw - pf.recall_platt).abs().max()), src)

# reference band of the realised FPR / target under no shift (scripts/threshold_null_band.py)
put_null_band(R / "threshold_null_band.csv", "")
put_rules(R / "threshold_rules.csv", "")

# day blocks that each window touches (a window does not start at a day boundary)
put("nWindowBlocksMin", rw.n_days.min(), src, "{:.0f}")
put("nWindowBlocksMax", rw.n_days.max(), src, "{:.0f}")

# --- three zones against policies A and B at the same K
src = "review_budget.csv + review_budget_recall_ci.csv"
rb = pd.read_csv(R / "review_budget.csv")
rb["gain"] = rb.recall_cum - rb.recall_policy_a
rci = pd.read_csv(R / "review_budget_recall_ci.csv")
for m, w in MODELS.items():
    b = rb[rb.model == m]
    put_stats(f"recallPolicyB{w}", b[b.k == b.k.min()], "recall_policy_b", src)
    put_stats(f"blockPerDay{w}", b[b.k == b.k.min()], "block_per_day", src, "{:.1f}")
    put_stats(f"blockFalsePerDay{w}", b[b.k == b.k.min()], "block_false_per_day", src, "{:.1f}")
    for k, kw in KWORD.items():
        g = b[b.k == k]
        c = rci[(rci.model == m) & (rci.k == k)].iloc[0]
        put_stats(f"recallThreeZone{w}{kw}", g, "recall_cum", src)
        put(f"recallThreeZone{w}{kw}Lo", c.ci_low, src)
        put(f"recallThreeZone{w}{kw}Hi", c.ci_high, src)
        put_stats(f"recallPolicyA{w}{kw}", g, "recall_policy_a", src)
        put_stats(f"gainVsA{w}{kw}", g, "gain", src)
        put(f"gainVsA{w}{kw}Lo", c.diff_vs_a_low, src)
        put(f"gainVsA{w}{kw}Hi", c.diff_vs_a_high, src)
# largest gain over policy A (seed mean) of any model from K = 300 upwards
put("gainVsAMaxFromKthreehundred",
    rb[rb.k >= 300].groupby(["model", "k"]).gain.mean().max(), src)

# same total alerts: recall equals policy A, the expert reviews K instead of K + BLOCK rows
src = "review_workload_split.csv"
ws = pd.read_csv(R / src)
put("recallGapEqualTotalMax", (ws.recall_cum - ws.recall_policy_a_equal_total).abs().max(), src)
# expert who recognises a fraud in WARN with probability p (p = 1 above). The three zones reach
# recall_block + p recall_warn, policy A p recall_policy_a and policy A= p recall_cum, so the three
# zones exceed A= by (1 - p) recall_block. Keys at the lowest p of the grid {0.7, 0.8, 0.9, 1.0}.
src = "review_budget.csv"
P_LOW = 0.7
for m, w in MODELS.items():
    b = rb[rb.model == m].copy()
    b["gap"] = (1 - P_LOW) * b.recall_block
    b["gain_p"] = b.recall_block + P_LOW * (b.recall_warn - b.recall_policy_a)
    put_stats(f"gapEqualTotal{w}Pseven", b[b.k == b.k.min()], "gap", src)
    for k in (30, 1000):
        put_stats(f"gainVsA{w}{KWORD[k]}Pseven", b[b.k == k], "gain_p", src)

src = "review_workload_split.csv"
ws["saved_pct"] = 100 * ws.block_per_day / ws.alerts_per_day
for m, w in MODELS.items():
    for k, kw in KWORD.items():
        put_stats(f"workSavedPct{w}{kw}", ws[(ws.model == m) & (ws.k == k)], "saved_pct", src,
                  "{:.1f}")

# daily automatic declines |B_d| over the full test days (scripts/block_per_day.py). Each number is
# the mean over seeds of a statistic over days. SdDays is the std over days, not over seeds.
src = "block_per_day_summary.csv"
bd = pd.read_csv(R / src)
assert bd.n_days.nunique() == 1, "every seed and model must use the same full test days"
put("nFullDaysTest", bd.n_days.iloc[0], src, "{:.0f}")
# false declines that the BLOCK target allows on a full test day: target FPR x legitimate rows
days = pd.read_csv(R / "block_per_day.csv").drop_duplicates("day")
legit = (days.rows - days.fraud)[days.full_day]
put("targetFalseBlockPerFullDay", BLOCK_FPR * legit.mean(), "block_per_day.csv", "{:.1f}")
BD_STATS = {"mean": "Mean", "std": "SdDays", "q90": "Qninety", "max": "Max"}
for m, w in MODELS.items():
    for cnt, word in (("block", "blockDay"), ("block_false", "blockFalseDay")):
        g = bd[(bd.model == m) & (bd["count"] == cnt)]
        assert len(g) == len(seeds), f"{src}: {m} {cnt} must have one row per seed"
        for st, sw in BD_STATS.items():
            put(f"{word}{w}{sw}", g[st].mean(), src, "{:.1f}")
    g = bd[(bd.model == m) & (bd["count"] == "block")]
    put(f"blockDay{w}MaxToMean", (g["max"] / g["mean"]).mean(), src, "{:.1f}")
    g = bd[(bd.model == m) & (bd["count"] == "block_per_1k")]
    put(f"blockDayPerThousand{w}Mean", g["mean"].mean(), src, "{:.1f}")

# --- card groups at target FPR 1%
src = "by_card_group.csv + by_card_group_ci.csv"
cg = pd.read_csv(R / "by_card_group.csv").merge(pd.read_csv(R / "by_card_group_ci.csv"),
                                                on=["model", "group", "target_fpr"], how="left")
for gname, gw in GWORD.items():
    n_rows, n_fraud = EXPECTED[GROUPS[gname][0]]
    put(f"groupRows{gw}", n_rows, "card_groups.EXPECTED", "{:,.0f}")
    put(f"groupFraud{gw}", n_fraud, "card_groups.EXPECTED", "{:,.0f}")
    for m, w in MODELS.items():
        g = cg[(cg.model == m) & (cg.group == gname)]
        put_stats(f"groupRecall{w}{gw}", g[g.target_fpr == 0.01], "recall", src,
                  lo="recall_lo", hi="recall_hi")
        put_stats(f"groupPrauc{w}{gw}", g[g.target_fpr.isna()], "pr_auc", src)

# --- descriptive: rank agreement
src = "rank_agreement.csv"
ra = pd.read_csv(R / src)
for _, r in ra.iterrows():
    kw = KWORD[int(r.k)]
    put(f"rho{kw}", r.rho, src, "{:.2f}")
    put(f"rhoSeed{kw}Mean", r.rho_seed_mean, src, "{:.2f}")
    put(f"rhoSeed{kw}Std", r.rho_seed_std, src, "{:.2f}")
src = "rank_agreement_models.csv"
rm = pd.read_csv(R / src)
for m, w in MODELS.items():
    for k, kw in KWORD.items():
        put_stats(f"recallNew{w}{kw}", rm[rm.model == m], f"recall_new_k{k}", src)

# --- PR AUC of every model against the best one (paired two-level bootstrap of the mean)
src = "pairwise_significance.csv"
pw = pd.read_csv(R / src)
pw = pw[pw.metric == "pr_auc"]
assert pw.reference.nunique() == 1
put(f"pairReference{MODELS[pw.reference.iloc[0]]}", 1, src, "{:.0f}")
for _, r in pw.iterrows():
    w = MODELS[r.model]
    put(f"prDiff{w}", r["diff"], src)
    put(f"prDiff{w}Lo", r.ci_low, src)
    put(f"prDiff{w}Hi", r.ci_high, src)

# --- variants and other measures: recall by amount, a fixed WARN threshold, one WARN per card,
# card precision at K
src = "review_budget.csv"
for m, w in MODELS.items():
    for k, kw in KWORD.items():
        put_stats(f"recallAmount{w}{kw}", rb[(rb.model == m) & (rb.k == k)], "recall_amount", src)
# share of the fraud amount against the share of fraud transactions in BLOCK plus WARN, and the
# FPR (in %) and precision of BLOCK plus WARN
cell = rb.groupby(["k", "model"])[["recall_cum", "recall_amount", "fpr_cum"]].mean()
gap = (cell.recall_cum - cell.recall_amount).loc[30]
put("recallAmountGapKthirtyMin", gap.min(), src)
put("recallAmountGapKthirtyMax", gap.max(), src)
for k in (30, 100):
    put(f"fprCumPctMin{KWORD[k]}", 100 * cell.fpr_cum.loc[k].min(), src, "{:.1f}")
    put(f"fprCumPctMax{KWORD[k]}", 100 * cell.fpr_cum.loc[k].max(), src, "{:.1f}")
for m in ("logreg_embed", "xgboost"):
    put_stats(f"precisionCum{MODELS[m]}Kthirty", rb[(rb.model == m) & (rb.k == 30)],
              "precision_cum", src)
put_costs("", rb, {30: "Kthirty", 100: "Konehundred"}, src)
src = "fixed_warn_threshold.csv"
fw = pd.read_csv(R / src)
fw["days_over_pct"] = 100 * fw.days_over_k
for m, w in MODELS.items():
    for k, kw in KWORD.items():
        g = fw[(fw.model == m) & (fw.k == k)]
        put_stats(f"fixedRatio{w}{kw}", g, "ratio_mean", src, "{:.2f}")
        put_stats(f"fixedRatioMax{w}{kw}", g, "ratio_max", src, "{:.2f}")
        put_stats(f"fixedDaysOverPct{w}{kw}", g, "days_over_pct", src, "{:.0f}")
        put_stats(f"fixedExcess{w}{kw}", g, "excess_per_day", src, "{:.1f}")
        put_stats(f"fixedRecallWarn{w}{kw}", g, "recall_warn_fixed", src)
        put_stats(f"topkRecallWarn{w}{kw}", g, "recall_warn_topk", src)
fm = fw.groupby(["model", "k"]).days_over_pct.mean()
put("fixedDaysOverPctMin", fm.min(), src, "{:.0f}")
put("fixedDaysOverPctMax", fm.max(), src, "{:.0f}")
src = "one_warn_per_card.csv"
oc = pd.read_csv(R / src)
oc["other_pct"] = 100 * oc.share_card_has_other_warn
RULE = {"top K per day": "Topk", "one WARN per card and day": "Onecard"}
for m, w in MODELS.items():
    for k, kw in KWORD.items():
        for rule, rw_ in RULE.items():
            g = oc[(oc.model == m) & (oc.k == k) & (oc.rule == rule)]
            put_stats(f"recall{rw_}{w}{kw}", g, "recall", src)
            put_stats(f"recallCardDay{rw_}{w}{kw}", g, "recall_card_day", src)
        put_stats(f"otherWarnPct{w}{kw}", oc[(oc.model == m) & (oc.k == k)
                                             & (oc.rule == "top K per day")], "other_pct", src,
                  "{:.0f}")
om = oc[oc.rule == "top K per day"].groupby(["model", "k"]).other_pct.mean()
put("otherWarnPctMin", om.min(), src, "{:.0f}")
put("otherWarnPctMax", om.max(), src, "{:.0f}")
src = "card_precision.csv"
cp = pd.read_csv(R / src)
put("cpDays", cp.n_days_used.min(), src, "{:.0f}")
for m, w in MODELS.items():
    for k, kw in KWORD.items():
        r = cp[(cp.model == m) & (cp.k == k)].iloc[0]
        for lab in ("cp", "ncp"):
            put(f"{lab}{w}{kw}Mean", r[f"{lab}_mean"], src)
            put(f"{lab}{w}{kw}Std", r[f"{lab}_std"], src)



def val_fraud_per_day(dataset: str) -> float:
    """Mean number of frauds per calendar day of the validation split."""
    v = pd.read_parquet(DATA / f"{dataset}/processed/val.parquet",
                        columns=["TransactionDT", "isFraud"])
    return float(v.groupby(v.TransactionDT // 86400).isFraud.sum().mean())


# realised FPR / target per window: range over models and windows
cell = rw.groupby(["target_fpr", "model", "window"]).fpr_ratio.mean()
for t, fpw in FPRWORD.items():
    put(f"fprRatioRange{fpw}Min", cell.loc[t].min(), "rolling_windows.csv", "{:.2f}")
    put(f"fprRatioRange{fpw}Max", cell.loc[t].max(), "rolling_windows.csv", "{:.2f}")
# budget ratio = K / validation frauds per day
src = "datasets/*/processed/val.parquet"
f_ieee = val_fraud_per_day("ieee-cis")
put("valFraudPerDay", f_ieee, src, "{:.2f}")
for k, kw in KWORD.items():
    put(f"budgetRatio{kw}", k / f_ieee, src, "{:.2f}")

# --- Sparkov, the second dataset: overall numbers only, every key starts with sparkov
if a.sparkov:
    S = Path(a.sparkov) / "tier1_multiseed"

    def sp(name: str) -> str:
        return key_of("sparkov", name)

    src = "sparkov: bootstrap_per_seed.csv"
    sbp = with_pooled_ci(pd.read_csv(S / "bootstrap_per_seed.csv"),
                         pd.read_csv(S / "seed_bootstrap_table.csv"))
    assert sorted(sbp.seed.unique()) == seeds, "Sparkov and IEEE-CIS must use the same seeds"
    for m, w in MODELS.items():
        put_stats(sp(f"prauc{w}"), sbp[(sbp.model == m) & (sbp.metric == "pr_auc")], "estimate",
                  src, lo="ci_low", hi="ci_high")
        for t, fpw in FPRWORD.items():
            put_stats(sp(f"recall{fpw}{w}"), sbp[(sbp.model == m) & (sbp.metric == FPRMETRIC[t])],
                      "estimate", src, lo="ci_low", hi="ci_high")

    src = "datasets/sparkov/processed/fingerprint.json"
    sfp = json.loads((DATA / src.removeprefix("datasets/")).read_text())
    ids = set(pd.read_csv(Path(a.sparkov) / "runs_log.csv").dataset_id.astype(str))
    assert ids == {sfp["id"]}, f"Sparkov runs used dataset_id {ids}, fingerprint {sfp['id']}"
    for split, w in {"train": "Train", "val": "Val", "test": "Test"}.items():
        s = sfp["splits"][split]
        put(sp(f"dataRows{w}"), s["rows"], src, "{:,.0f}")
        put(sp(f"dataFraudPct{w}"), 100 * s["fraud_rate"], src, "{:.2f}")
        put(sp(f"dataDays{w}"), (s["t_max"] - s["t_min"]) / 86400, src, "{:.1f}")
    put(sp("dataRowsTotal"), sum(s["rows"] for s in sfp["splits"].values()), src, "{:,.0f}")
    ste = sfp["splits"]["test"]
    ste_days = (ste["t_max"] - ste["t_min"]) / 86400
    put(sp("testRowsPerDay"), ste["rows"] / ste_days, src, "{:,.0f}")
    put(sp("testFraudPerDay"), round(ste["rows"] * ste["fraud_rate"]) / ste_days, src, "{:.1f}")
    put(sp("nWindowSpanDays"), ste_days / 4, src, "{:.1f}")
    # cards and card groups of the Sparkov test set, counted from the split itself
    src = "datasets/sparkov/processed/*.parquet + card_groups.assign_card_status"
    tr_, va_, te_ = (pd.read_parquet(DATA / f"sparkov/processed/{x}.parquet")
                     for x in ("train", "val", "test"))
    put(sp("nCards"), pd.concat([tr_.card1, va_.card1, te_.card1]).nunique(), src, "{:,.0f}")
    status = assign_card_status(tr_, va_, te_, te_.isFraud.to_numpy())
    for gname, gw in GWORD.items():
        in_g = pd.Series(status).isin(GROUPS[gname]).to_numpy()
        put(sp(f"groupRows{gw}"), in_g.sum(), src, "{:,.0f}")
        put(sp(f"groupFraud{gw}"), te_.isFraud.to_numpy()[in_g].sum(), src, "{:,.0f}")

    # Sparkov reference band: original split, then validation and windows matched to IEEE-CIS
    put_null_band(S / "threshold_null_band.csv", "sparkov")
    put_null_band(S / "threshold_null_band_matched.csv", "sparkovMatched")
    put_rules(S / "threshold_rules.csv", "sparkov")
    # Sparkov: realised FPR / target per test window, and its range over models and windows
    src = "sparkov: rolling_windows.csv + rolling_windows_ci.csv"
    srw = pd.read_csv(S / "rolling_windows.csv").merge(
        pd.read_csv(S / "rolling_windows_ci.csv"), on=["model", "target_fpr", "window"])
    for m, w in MODELS.items():
        for t, fpw in FPRWORD.items():
            for win, ww in WWORD.items():
                g = srw[(srw.model == m) & (srw.target_fpr == t) & (srw.window == win)]
                put_stats(sp(f"fprRatio{w}{fpw}{ww}"), g, "fpr_ratio", src, "{:.2f}",
                          lo="fpr_ratio_lo", hi="fpr_ratio_hi")
    put(sp("nWindowBlocksMin"), srw.n_days.min(), src, "{:.0f}")
    put(sp("nWindowBlocksMax"), srw.n_days.max(), src, "{:.0f}")
    # window intervals (two-level CI of the mean over seeds) that do not contain the target
    cell = srw.groupby(["target_fpr", "model", "window"])[["fpr_ratio_lo", "fpr_ratio_hi"]].mean()
    put(sp("nWindowCells"), len(cell.loc[0.001]), src, "{:.0f}")
    for t, fpw in FPRWORD.items():
        c_ = cell.loc[t]
        put(sp(f"nWindowsExclOne{fpw}"), ((c_.fpr_ratio_lo > 1) | (c_.fpr_ratio_hi < 1)).sum(),
            src, "{:.0f}")
    # the cell (model, window) with the lowest mean ratio at 1%, reported without its name
    one = srw[srw.target_fpr == 0.01]
    m_, w_ = one.groupby(["model", "window"]).fpr_ratio.mean().idxmin()
    put_stats(sp("fprRatioLowestFprone"), one[(one.model == m_) & (one.window == w_)],
              "fpr_ratio", src, "{:.2f}", lo="fpr_ratio_lo", hi="fpr_ratio_hi")
    cell = srw.groupby(["target_fpr", "model", "window"]).fpr_ratio.mean()
    for t, fpw in FPRWORD.items():
        put(sp(f"fprRatioRange{fpw}Min"), cell.loc[t].min(), src, "{:.2f}")
        put(sp(f"fprRatioRange{fpw}Max"), cell.loc[t].max(), src, "{:.2f}")

    # Sparkov: the main K grid, then the supplementary grid at the same budget ratio
    srb = pd.read_csv(S / "review_budget.csv")
    srci = pd.read_csv(S / "review_budget_recall_ci.csv")
    xrb = pd.read_csv(S / "review_budget_extra_k.csv")
    xrci = pd.read_csv(S / "review_budget_recall_ci_extra_k.csv")
    assert sorted(xrb.k.unique()) == list(KWORD_EXTRA), "supplementary K grid differs"
    for frame, cis, words, src in [
            (srb, srci, KWORD, "sparkov: review_budget.csv + review_budget_recall_ci.csv"),
            (xrb, xrci, KWORD_EXTRA,
             "sparkov: review_budget_extra_k.csv + review_budget_recall_ci_extra_k.csv")]:
        frame["gain"] = frame.recall_cum - frame.recall_policy_a
        frame["saved_pct"] = 100 * frame.block_per_day / frame.alerts_per_day
        for m, w in MODELS.items():
            b = frame[frame.model == m]
            for k, kw in words.items():
                g = b[b.k == k]
                c = cis[(cis.model == m) & (cis.k == k)].iloc[0]
                put_stats(sp(f"recallThreeZone{w}{kw}"), g, "recall_cum", src)
                put(sp(f"recallThreeZone{w}{kw}Lo"), c.ci_low, src)
                put(sp(f"recallThreeZone{w}{kw}Hi"), c.ci_high, src)
                put_stats(sp(f"recallPolicyA{w}{kw}"), g, "recall_policy_a", src)
                put_stats(sp(f"gainVsA{w}{kw}"), g, "gain", src)
                put(sp(f"gainVsA{w}{kw}Lo"), c.diff_vs_a_low, src)
                put(sp(f"gainVsA{w}{kw}Hi"), c.diff_vs_a_high, src)
                put_stats(sp(f"workSavedPct{w}{kw}"), g, "saved_pct", src, "{:.1f}")
    put_stats(sp("recallAmountXGBoostKfour"), xrb[(xrb.model == "xgboost") & (xrb.k == 4)],
              "recall_amount", "sparkov: review_budget_extra_k.csv")
    put_costs("sparkov", xrb, {4: "Kfour", 13: "Kthirteen"}, "sparkov: review_budget_extra_k.csv")
    put(sp("gainVsAMaxFromKthirtynine"),
        xrb[xrb.k >= 39].groupby(["model", "k"]).gain.mean().max(),
        "sparkov: review_budget_extra_k.csv")
    src = "sparkov: review_budget.csv"
    for m, w in MODELS.items():
        b = srb[(srb.model == m) & (srb.k == srb.k.min())]
        put_stats(sp(f"recallPolicyB{w}"), b, "recall_policy_b", src)
        put_stats(sp(f"blockPerDay{w}"), b, "block_per_day", src, "{:.1f}")
        put_stats(sp(f"blockFalsePerDay{w}"), b, "block_false_per_day", src, "{:.1f}")
        put_stats(sp(f"fprBlockPct{w}"), b.assign(p=100 * b.fpr_block), "p", src, "{:.3f}")
    both = pd.concat([srb, xrb])
    put(sp("recallGapEqualTotalMax"),
        (both.recall_cum - both.recall_policy_a_equal_total).abs().max(),
        "sparkov: review_budget.csv + review_budget_extra_k.csv")

    sbd = pd.read_csv(S / "block_per_day_summary.csv")
    assert sbd.n_days.nunique() == 1, "every seed and model must use the same full test days"
    src = "sparkov: block_per_day_summary.csv"
    put(sp("nFullDaysTest"), sbd.n_days.iloc[0], src, "{:.0f}")
    for m, w in MODELS.items():
        for cnt, word in (("block", "blockDay"), ("block_false", "blockFalseDay")):
            g = sbd[(sbd.model == m) & (sbd["count"] == cnt)]
            assert len(g) == len(seeds), f"{src}: {m} {cnt} must have one row per seed"
            for st, sw in BD_STATS.items():
                put(sp(f"{word}{w}{sw}"), g[st].mean(), src, "{:.1f}")
        g = sbd[(sbd.model == m) & (sbd["count"] == "block_per_1k")]
        put(sp(f"blockDayPerThousand{w}Mean"), g["mean"].mean(), src, "{:.1f}")

    # budget ratio of Sparkov. The supplementary grid follows from the ratio to IEEE-CIS.
    src = "datasets/*/processed/val.parquet"
    f_spk = val_fraud_per_day("sparkov")
    put(sp("valFraudPerDay"), f_spk, src, "{:.2f}")
    assert [round(k * f_spk / f_ieee) for k in KWORD] == list(KWORD_EXTRA), \
        "the supplementary grid is not the main grid times the ratio of validation frauds per day"
    for kx, kxw in KWORD_EXTRA.items():
        put(sp(f"budgetRatio{kxw}"), kx / f_spk, src, "{:.2f}")
    for k, kw in KWORD.items():
        put(sp(f"budgetRatio{kw}"), k / f_spk, src, "{:.1f}")


OUT.parent.mkdir(parents=True, exist_ok=True)
# 17 significant digits keep every float exact when the CSV is read back
pd.DataFrame([{"key": k, **v} for k, v in NUM.items()]).to_csv(OUT, index=False,
                                                                float_format="%.17g")
print(f"[OK] {len(NUM)} numbers from {R}" + (f" and {a.sparkov}" if a.sparkov else ""))
print(f"[OK] wrote {OUT}")
