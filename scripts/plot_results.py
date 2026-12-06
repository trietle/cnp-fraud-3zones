"""Plot the pooled results of the seeds as vector PDF figures.

Reads <results>/tier1_multiseed/*.csv (and the same files of Sparkov) and writes to --out:
    gain_vs_ratio.pdf   recall gain of the three-zone policy over policy A against the budget
                        ratio r = K / validation frauds per day, IEEE-CIS and Sparkov, and
                        for XGBoost on IEEE-CIS when an expert recognises a fraud in WARN with
                        probability p in {0.7, 0.8, 0.9, 1.0}
    card_groups.pdf     recall at FPR 1% of each card group
    fpr_windows_both.pdf  realised FPR / target FPR over the four test windows, IEEE-CIS and
                          Sparkov on one y axis (only with --sparkov), with the reference band of
                          threshold_null_band.csv (scripts/threshold_null_band.py)
With --lang vi the labels are in Vietnamese.
Lines are means over seeds. Shaded bands and error bars are 95% two-level bootstrap CIs of the
mean over seeds (test days and seeds). The reference band is that of the mean over seeds
(threshold_null_band_pooled.csv). Platt scaling is monotone and leaves FPR and recall unchanged
(platt_fpr_comparison.csv), so fpr_windows_both.pdf has no separate Platt panel.

Example:
    PYTHONPATH=src uv run python scripts/plot_results.py \\
        --results fraud_baselines_from_github_tuned_t4 --sparkov sparkov_from_github_tuned_t4 \\
        [--lang vi] [--out <folder>]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = ["logreg_embed", "lightgbm", "xgboost", "catboost", "mlp", "resnet_attn"]
LABELS = {"logreg_embed": "LogReg", "lightgbm": "LightGBM", "xgboost": "XGBoost",
          "catboost": "CatBoost", "mlp": "MLP", "resnet_attn": "ResNet-Attn"}
# categorical slots 1 to 8 of the dataviz reference palette, in fixed order
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COLOR = dict(zip(MODELS, SLOTS[:len(MODELS)], strict=True))
MARKER = dict(zip(MODELS, ["o", "s", "^", "D", "v", "P"], strict=True))
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
WIDTH = 6.30  # inches, \textwidth of sn-jnl with iicol (455 pt), so 8 pt in the figure prints as 8 pt

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "figure.constrained_layout.use": True,  # axes fill WIDTH, so the PDF is close to \textwidth
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
})

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="fraud_baselines_from_github_tuned_t4",
                help="results folder <OUT_ROOT>_<RUN_SUFFIX> that holds tier1_multiseed/")
ap.add_argument("--sparkov", default=None,
                help="results folder of Sparkov. Adds its panel of gain_vs_ratio.pdf and "
                     "fpr_windows_both.pdf")
ap.add_argument("--lang", choices=["en", "vi"], default="en", help="language of the labels")
ap.add_argument("--out", default=None,
                help="output folder (default: <results>/tier1_multiseed/figures)")
a = ap.parse_args()
R = Path(a.results) / "tier1_multiseed"
F = Path(a.out) if a.out else R / "figures"
TEXT = {
    "en": {"zones": "Three zones", "polA": "Policy A (review only)",
           "polB": "Policy B (block only)",
           "kaxis": "$K$",
           "raxis": "Budget ratio $r = K$ / validation frauds per day (log scale)",
           "gain": "Recall gain over policy A",
           "band": "Reference band (no shift)",
           "recall": "Recall (test)", "recall1": "Recall at FPR 1% (test)",
           "target": "Target FPR", "ratio": "Realised FPR / target FPR",
           "window": "Consecutive test window",
           "Known fraud card": "Known fraud card", "Seen, no fraud": "Seen, no fraud",
           "New card": "New card", "No uid": "No uid"},
    "vi": {"zones": "Ba vùng", "polA": "Chính sách A (chỉ rà soát)",
           "polB": "Chính sách B (chỉ chặn)",
           "kaxis": "$K$",
           "raxis": "Tỷ số ngân sách $r = K$ / số fraud mỗi ngày trên validation (thang log)",
           "gain": "Mức tăng recall so với chính sách A",
           "band": "Dải tham chiếu (không dịch chuyển)",
           "recall": "Recall (tập test)", "recall1": "Recall tại FPR 1% (tập test)",
           "target": "FPR mục tiêu", "ratio": "FPR thực tế / FPR mục tiêu",
           "window": "Cửa sổ test liên tiếp",
           "Known fraud card": "Thẻ có gian lận trước đó",
           "Seen, no fraud": "Thẻ đã thấy nhưng chưa có gian lận",
           "New card": "Thẻ mới", "No uid": "Không định danh được"},
}[a.lang]
F.mkdir(parents=True, exist_ok=True)

# --- gain of the three zones over policy A against the budget ratio r = K / validation frauds
# per day, one panel per dataset. Sparkov uses its K grid with the same r (review_budget_extra_k).
SUMMARY = pd.read_csv(R / "results_summary.csv", float_precision="round_trip").set_index("key")
RATIO_SETS = [("IEEE-CIS", R, "", "valFraudPerDay")]
if a.sparkov:
    RATIO_SETS.append(("Sparkov", Path(a.sparkov) / "tier1_multiseed", "_extra_k",
                       "sparkovValFraudPerDay"))
R_TICKS = [0.3, 1, 3, 10]  # plain log ticks of r. The grid points are marked on top.


def ratio_axis(ax, ks, per_day, name):
    """Log axis of r = K / per_day at the bottom, with the K grid of the dataset on top
    (every second point labelled)."""
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(R_TICKS, [f"{x:g}" for x in R_TICKS])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([], minor=True)
    top = ax.secondary_xaxis("top")
    labels = [str(k) if i % 2 == 0 else "" for i, k in enumerate(ks)]
    top.set_xticks(np.array(ks) / per_day, labels)
    top.set_xticks([], minor=True)
    top.tick_params(colors=MUTED)
    top.set_xlabel(f"{name}: {TEXT['kaxis']}", color=INK)


# last panel: an expert who recognises a fraud in WARN with probability p (p = 1 elsewhere). The
# three zones reach recall_block + p recall_warn and policy A p recall_policy_a (XGBoost, IEEE-CIS).
P_GRID = [1.0, 0.9, 0.8, 0.7]
fig, axes = plt.subplots(1, len(RATIO_SETS) + 1, figsize=(WIDTH, 2.9), sharex=True,
                         sharey=True, squeeze=False)
for ax, (name, res, suffix, fkey) in zip(axes[0], RATIO_SETS, strict=False):
    rb = pd.read_csv(res / f"review_budget{suffix}.csv")
    rci = pd.read_csv(res / f"review_budget_recall_ci{suffix}.csv")
    rb["gain"] = rb.recall_cum - rb.recall_policy_a
    gain = rb.groupby(["model", "k"]).gain.mean()
    per_day = SUMMARY.loc[fkey, "value"]
    ks = sorted(rb.k.unique())
    for m in MODELS:
        g = gain.loc[m].loc[ks]
        c = rci[rci.model == m].set_index("k").loc[ks]
        r = np.array(ks) / per_day
        ax.fill_between(r, c.diff_vs_a_low, c.diff_vs_a_high, color=COLOR[m], alpha=0.12,
                        linewidth=0)
        ax.plot(r, g, color=COLOR[m], marker=MARKER[m], markersize=3.5, label=LABELS[m])
    ratio_axis(ax, ks, per_day, name)
h, lab = axes[0, 0].get_legend_handles_labels()
ax = axes[0, -1]
rb = pd.read_csv(R / "review_budget.csv")
x = rb[rb.model == "xgboost"]
ks = sorted(x.k.unique())
per_day = SUMMARY.loc["valFraudPerDay", "value"]
for p, ls in zip(P_GRID, ["-", "--", "-.", ":"], strict=True):
    g = (x.recall_block + p * (x.recall_warn - x.recall_policy_a)).groupby(x.k).mean().loc[ks]
    ax.plot(np.array(ks) / per_day, g, color=COLOR["xgboost"], linestyle=ls, linewidth=1.2,
            label=f"$p = {p:g}$")
ratio_axis(ax, ks, per_day, "IEEE-CIS, XGBoost")
ax.legend(frameon=False, loc="upper right", handlelength=2.2)
fig.supxlabel(TEXT["raxis"], fontsize=8, y=-0.04)
axes[0, 0].set_ylabel(TEXT["gain"])
fig.legend(h, lab, loc="outside upper center", ncol=6, frameon=False,
           columnspacing=1.2, handletextpad=0.3)
fig.savefig(F / "gain_vs_ratio.pdf")
plt.close(fig)

# --- recall by card group at FPR 1%
cg = pd.read_csv(R / "by_card_group.csv").merge(pd.read_csv(R / "by_card_group_ci.csv"),
                                                on=["model", "group", "target_fpr"])
cg = cg[cg.target_fpr == 0.01]
groups = ["Known fraud card", "Seen, no fraud", "New card", "No uid"]
g = cg.groupby(["model", "group"])[["recall", "recall_lo", "recall_hi"]].mean()
fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
x = np.arange(len(MODELS))
w = 0.8 / len(groups)
for i, grp in enumerate(groups):
    v = g.xs(grp, level="group").loc[MODELS]
    ax.bar(x + (i - 1.5) * w, v.recall, width=w - 0.02, color=SLOTS[i], label=TEXT[grp],
           edgecolor="white", linewidth=0.5)
    ax.errorbar(x + (i - 1.5) * w, v.recall, yerr=[v.recall - v.recall_lo, v.recall_hi - v.recall],
                fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
ax.set_xticks(x, [LABELS[m] for m in MODELS])
ax.set_ylabel(TEXT["recall1"])
ax.set_ylim(0, 1)
ax.grid(axis="x", visible=False)
ax.legend(ncol=4 if a.lang == "en" else 2, frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, 1.15 if a.lang == "en" else 1.27))
fig.savefig(F / "card_groups.pdf")
plt.close(fig)

# --- realised FPR / target over the four test windows
# The ratio is drawn on a log axis, so 0.5 and 2 times the target are equally far from 1.
# The models of one window sit side by side on a shaded band and are not joined by lines.
wins = ["W1", "W2", "W3", "W4"]
FPR_PANELS = {0.001: [0.125, 0.25, 0.5, 1, 2, 4], 0.01: [0.75, 1, 1.5]}   # target: y ticks


def fpr_window_panels(axes, results, name=""):
    """One panel per target FPR (0.1% and 1%): realised FPR / target of each model and window."""
    r = Path(results) / "tier1_multiseed"
    rw = pd.read_csv(r / "rolling_windows.csv").merge(
        pd.read_csv(r / "rolling_windows_ci.csv"), on=["model", "target_fpr", "window"])
    s = rw.groupby(["target_fpr", "model", "window"])[["fpr_ratio", "fpr_ratio_lo",
                                                        "fpr_ratio_hi"]].mean()
    # reference band of the mean over seeds under no shift
    band = pd.read_csv(r / "threshold_null_band_pooled.csv").set_index(
        ["target_fpr", "model", "window"])[["band_lo", "band_hi"]].sort_index()
    for ax, (t, ticks) in zip(axes, FPR_PANELS.items(), strict=True):
        ax.axhline(1.0, color=MUTED, linewidth=0.8, linestyle="--")
        for i in range(0, len(wins), 2):
            ax.axvspan(i - 0.5, i + 0.5, color=GRID, alpha=0.45, linewidth=0, zorder=0)
        for j, m in enumerate(MODELS):
            v = s.loc[(t, m)].loc[wins]
            xs = np.arange(len(wins)) + (j - 2.5) * 0.13
            b = band.loc[(t, m)].loc[wins]
            ax.vlines(xs, b.band_lo, b.band_hi, color=COLOR[m], alpha=0.25, linewidth=4.5,
                      zorder=1)
            ax.errorbar(xs, v.fpr_ratio, yerr=[v.fpr_ratio - v.fpr_ratio_lo,
                                              v.fpr_ratio_hi - v.fpr_ratio],
                        color=COLOR[m], marker=MARKER[m], markersize=3.5, linewidth=0,
                        elinewidth=0.6, label=LABELS[m])
        ax.set_xticks(range(len(wins)), wins)
        ax.set_xlim(-0.5, len(wins) - 0.5)
        ax.grid(axis="x", visible=False)
        ax.set_yscale("log")
        ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
        ax.set_yticks([], minor=True)
        title = f"{name}{TEXT['target']} {t * 100:g}%"
        ax.set_title(title.replace(", T", ", t"), color=INK)
    axes[0].set_ylabel(TEXT["ratio"])


LEGEND = dict(loc="upper center", ncol=6, frameon=False, columnspacing=1.2, handletextpad=0.3)
# --- the same panels for both datasets. Each column (target FPR) shares its y axis.
if a.sparkov:
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.0), sharex=True, sharey="col",
                             gridspec_kw={"hspace": 0.28, "wspace": 0.22})
    fpr_window_panels(axes[0], a.results, "IEEE-CIS, ")
    fpr_window_panels(axes[1], a.sparkov, "Sparkov, ")
    for ax in axes[1]:
        ax.set_xlabel(TEXT["window"])
    h, lab = axes[0, 0].get_legend_handles_labels()
    h.append(matplotlib.patches.Patch(color=MUTED, alpha=0.35, linewidth=0))
    lab.append(TEXT["band"])
    fig.legend(h, lab, **{**LEGEND, "loc": "outside upper center", "ncol": 4})
    fig.savefig(F / "fpr_windows_both.pdf")
    plt.close(fig)

print(f"[OK] wrote figures to {F}: {', '.join(sorted(p.name for p in F.glob('*.pdf')))}")
