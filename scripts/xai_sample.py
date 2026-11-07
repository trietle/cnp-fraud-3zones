"""XAI on a fixed sample of test rows, for the models of one seed.

The sample has up to 300 fraud rows plus random non-fraud rows, 1000 rows in total. It is chosen
with XAI_ROW_SEED, which is separate from the training seed, so every seed explains the same rows.
The explanation only reads the saved model. Test is not used to choose a model or a parameter.
Trees use TreeSHAP and networks use integrated gradients. Attributions are in log odds.
Part 2 repeats the deletion test with values drawn from the training rows instead of a fixed
baseline, to check whether the fixed baseline creates rows outside the data distribution.

Example: uv run python scripts/xai_sample.py --seed 95
Writes xai_metrics.csv, xai_attributions.npz, xai_agreement_spearman.csv, xai_ood_check.csv and
plots to <OUT_ROOT>_<suffix>/tier1_seed_<seed>/. Rows of models that are not run are kept.
"""

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fraud_exp.data.loading import (  # noqa: E402
    load_fingerprint,
    load_split_frame,
    resolve_data_root,
)
from fraud_exp.experiments.config import load_config  # noqa: E402
from fraud_exp.experiments.layout import load_model, merge_rows, seed_dir  # noqa: E402
from fraud_exp.experiments.runner import fit_preprocessor  # noqa: E402
from fraud_exp.models.base import build_model  # noqa: E402
from fraud_exp.seeding import seed_everything  # noqa: E402
from fraud_exp.xai.explain import (  # noqa: E402
    deletion_report,
    global_importance,
    integrated_gradients,
    merge_duplicates,
    rank_agreement,
    sparsity,
    stability,
    tree_shap,
)
from fraud_exp.xai.warn import KS, XAI_ROW_SEED, pick_fixed_sample  # noqa: E402

TREES = ("lightgbm", "xgboost", "catboost")
ALL_MODELS = ("logreg_embed", "lightgbm", "xgboost", "catboost", "mlp", "resnet_attn")
COLORS = dict(zip(ALL_MODELS, ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#72b7b2"],
                  strict=True))

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=95)
ap.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=ALL_MODELS)
ap.add_argument("--out-root", default=None, help="OUT_ROOT of the layout (env OUT_ROOT)")
ap.add_argument("--run-suffix", default=None, help="RUN_SUFFIX of the layout (env RUN_SUFFIX)")
a = ap.parse_args()

seed_everything(a.seed, True)
d = load_config([])["data"]
split_dir = resolve_data_root(d["data_root"]) / d["split_subdir"]
train, test = load_split_frame(split_dir, "train"), load_split_frame(split_dir, "test")
y_te = test["isFraud"].to_numpy()
pick = pick_fixed_sample(y_te)
print(f"sample: {len(pick)} test rows, {int(y_te[pick].sum())} fraud (XAI_ROW_SEED {XAI_ROW_SEED})")

d_out = seed_dir(a.seed, a.out_root, a.run_suffix)
out, plots = d_out / "metrics", d_out / "plots"
dataset_id = load_fingerprint(split_dir).get("id", "unknown")

XAI, rows, curves, extra = {}, [], {}, {}
feat = None
for name in a.models:
    cfg = load_config([f"model={name}", f"seed={a.seed}"])
    cfg.update(_dataset_id=dataset_id, out_root=a.out_root, run_suffix=a.run_suffix)
    pre = fit_preprocessor(cfg, train)
    model = build_model(cfg["model"], a.seed)
    load_model(model, name, d_out)
    ds_tr, ds_te = pre.transform(train, "train"), pre.transform(test, "test")
    cols, order = list(ds_te.X.columns), pre.cat_cols + pre.num_cols
    feat = feat or order
    is_tree = name in TREES
    X_all, bg_src = ds_te.X.to_numpy("float32"), ds_tr.X.to_numpy("float32")
    n_cat = len(pre.cat_cols)
    if is_tree:    # baseline: numerics -> train median, category -> unknown (NaN for trees)
        base = np.r_[np.full(n_cat, np.nan),
                     [pre.medians[c] for c in pre.num_cols]].astype("float32")
    else:          # code 0 for neural nets
        n_num = len(pre.num_cols)
        base = np.r_[np.zeros(n_cat), np.median(bg_src[:50_000, n_cat:n_cat + n_num], axis=0),
                     np.zeros(len(pre.ind_cols))].astype("float32")
    bg = bg_src[np.random.default_rng(XAI_ROW_SEED).choice(
        len(bg_src), size=min(20_000, len(bg_src)), replace=False)]
    del ds_tr

    def predict(A, model=model, cols=cols, is_tree=is_tree):
        return model.predict_proba(pd.DataFrame(A, columns=cols) if is_tree
                                   else A.astype("float32"))

    X_ = X_all[pick]
    if is_tree:
        attr = tree_shap(model.clf, ds_te.X.iloc[pick], name, getattr(model, "cat_cols", None))
        attr_feat = attr
    else:
        attr = integrated_gradients(model.net, X_, base, steps=32, device=model.device)
        df = pd.DataFrame(attr, columns=cols)
        for ind, src in pre.ind_src.items():     # add each indicator to the numeric it came from
            if ind in df:
                df[src] = df[src] + df.pop(ind)
        attr_feat = df[order].to_numpy()
    attr_feat = merge_duplicates(attr_feat, order)   # amt_log is a copy of TransactionAmt
    imp = global_importance(attr_feat)
    dele = deletion_report(predict, X_, attr, base, ks=KS, seed=XAI_ROW_SEED)
    dele_m = deletion_report(predict, X_, attr, base, ks=KS, seed=XAI_ROW_SEED, background=bg)
    stab = stability(attr, top_k=20, seed=XAI_ROW_SEED)
    metrics_file = d_out / "metrics" / f"{name}.json"
    val_ap = json.loads(metrics_file.read_text())["pr_auc"] if metrics_file.exists() else np.nan
    rows.append(dict(
        model=name, val_pr_auc=val_ap, faithfulness_gain=dele["faithfulness_gain"],
        faithfulness_gain_marginal=dele_m["faithfulness_gain"],
        change_auc_random_marginal=dele_m["change_auc_random"], change_auc=dele["change_auc"],
        change_auc_random=dele["change_auc_random"], comprehensiveness=dele["comprehensiveness"],
        comprehensiveness_random=dele["comprehensiveness_random"], sufficiency=dele["sufficiency"],
        stability_spearman=stab["split_half_spearman"],
        stability_top20_jaccard=stab["top_k_jaccard"],
        features_for_80pct=sparsity(imp, 0.8)))
    XAI[name] = dict(attr_feat=attr_feat, importance=imp, p=predict(X_))
    curves[name] = dele
    if name == "lightgbm":
        extra["beeswarm"] = (attr, ds_te.X.iloc[pick])
    print(f"{name}: explained {len(pick)} rows", flush=True)
    del model, ds_te, X_all, bg_src

# Files
tab = pd.DataFrame(rows)
for r in rows:
    merge_rows(out / "xai_metrics.csv", tab[tab.model == r["model"]], r["model"])
npz = out / "xai_attributions.npz"
old = dict(np.load(npz)) if npz.exists() else {}
old.update({f"{k}_attr": v["attr_feat"] for k, v in XAI.items()})
np.savez_compressed(npz, **{**old, "rows": pick, "split": np.array("test"),
                            "row_seed": np.array(XAI_ROW_SEED)})
xai_table = tab.set_index("model")
print("\nHigher is better: faithfulness_gain, comprehensiveness, stability. "
      "Lower is better: sufficiency, features_for_80pct.")
print(xai_table.round(4).to_string())

# Plot 1: top 15 global importance per model (mean |attribution|)
names = list(XAI)
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax_, n in zip(axes.ravel(), names, strict=False):
    s = pd.Series(XAI[n]["importance"], index=feat).sort_values().tail(15)
    ax_.barh(s.index, s.values, color=COLORS.get(n, "#4c78a8"))
    ax_.set_title(f"{n}: top 15 features (mean |attribution|)", fontsize=10)
plt.tight_layout()
plt.savefig(plots / "xai_importance.png", dpi=120)
plt.close()

# Plot 2: deletion curve, model order against random order
fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.2), sharey=True)
axes = np.atleast_1d(axes)
for ax_, n in zip(axes, names, strict=True):
    c = curves[n]
    ax_.plot(c["ks"], c["change_top"], marker="o", label="top attributed first")
    ax_.plot(c["ks"], c["change_random"], marker="o", ls="--", color="gray", label="random order")
    ax_.set_title(n, fontsize=10)
    ax_.set_xlabel("features replaced (k)")
axes[0].set_ylabel("mean |change in probability|")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(plots / "xai_deletion.png", dpi=120)
plt.close()

# Plot 3: agreement of the global importance between models (Spearman)
agree = pd.DataFrame({x: {y: rank_agreement(XAI[x]["importance"], XAI[y]["importance"])["spearman"]
                          for y in names} for x in names})
agree.to_csv(out / "xai_agreement_spearman.csv")
fig, ax_ = plt.subplots(figsize=(5.5, 4.5))
im = ax_.imshow(agree.to_numpy(), vmin=0, vmax=1, cmap="viridis")
ax_.set_xticks(range(len(names)), names, rotation=45, ha="right")
ax_.set_yticks(range(len(names)), names)
for i in range(len(names)):
    for j in range(len(names)):
        ax_.text(j, i, f"{agree.iloc[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
ax_.set_title("Importance agreement (Spearman)")
plt.colorbar(im, fraction=0.046)
plt.tight_layout()
plt.savefig(plots / "xai_agreement.png", dpi=120)
plt.close()

# Plot 4: SHAP beeswarm for LightGBM (direction and size of each feature effect)
if "beeswarm" in extra:
    import shap

    shap.summary_plot(extra["beeswarm"][0], extra["beeswarm"][1], max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(plots / "xai_shap_beeswarm_lightgbm.png", dpi=120, bbox_inches="tight")
    plt.close()

# Local explanation: top 5 features of the fraud row with the highest LightGBM score
if "lightgbm" in XAI:
    fr = y_te[pick] == 1
    row = int(np.flatnonzero(fr)[np.argmax(XAI["lightgbm"]["p"][fr])])
    print(f"\nSample row {row} (true label = fraud). Top 5 attributions in log odds:")
    for n in names:
        s = pd.Series(XAI[n]["attr_feat"][row], index=feat)
        top5 = s.reindex(s.abs().sort_values(ascending=False).index).head(5)
        print(f"  {n:13s} p={XAI[n]['p'][row]:.3f} | "
              + ", ".join(f"{k} {v:+.2f}" for k, v in top5.items()))

# Part 2: does the fixed baseline create rows outside the data distribution (OOD)?
ood = pd.DataFrame({
    "type": ["tree" if m in TREES else "neural" for m in xai_table.index],
    "gain_baseline": xai_table["faithfulness_gain"],
    "gain_marginal": xai_table["faithfulness_gain_marginal"],
    "random_change_baseline": xai_table["change_auc_random"],
    "random_change_marginal": xai_table["change_auc_random_marginal"]})
ood["gain_drop"] = ood["gain_baseline"] - ood["gain_marginal"]
ood["random_change_ratio"] = ood["random_change_baseline"] / ood["random_change_marginal"]
ood.to_csv(out / "xai_ood_check.csv")
print("\nFaithfulness gain with the fixed baseline and with values drawn from the training rows")
print(ood.round(4).to_string())
print("\nMean by model type")
print(ood.groupby("type")[["gain_baseline", "gain_marginal", "gain_drop",
                           "random_change_ratio"]].mean().round(4).to_string())

fig, ax_ = plt.subplots(figsize=(7, 3.6))
xs = np.arange(len(ood))
ax_.bar(xs - 0.2, ood["gain_baseline"], 0.4, label="fixed baseline (median / unknown)")
ax_.bar(xs + 0.2, ood["gain_marginal"], 0.4, label="values drawn from train")
ax_.set_xticks(xs, ood.index, rotation=30, ha="right")
ax_.set_ylabel("faithfulness gain")
ax_.legend(fontsize=8)
ax_.set_title("Faithfulness gain by replacement rule")
plt.tight_layout()
plt.savefig(plots / "xai_ood_check.png", dpi=120)
plt.close()

by_type = ood.groupby("type")["gain_drop"].mean()
if {"tree", "neural"} <= set(by_type.index):
    tree_drop, nn_drop = by_type["tree"], by_type["neural"]
    print(f"\nMean gain_drop: trees {tree_drop:.3f}, neural {nn_drop:.3f}.")
    if nn_drop > 2 * max(tree_drop, 0.01):
        print("The neural models lose much more gain without the fixed baseline. Part of their "
              "high gain comes from out of distribution rows. Do not compare them with trees.")
    else:
        print("The neural models do not lose more gain than trees. OOD does not explain the gap. "
              "Still do not compare them directly, because TreeSHAP and IG are different methods.")
print(f"\nFiles in {out}")
