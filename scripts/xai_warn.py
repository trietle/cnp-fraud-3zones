"""XAI on the WARN zone of one model and seed, from the model saved by run_baseline.py.

WARN = the K highest scores of each day among the rows that are not BLOCK. The model explains
its own WARN rows, and a control of the same size drawn at random from the whole test set.
Trees (LightGBM, XGBoost, CatBoost) use TreeSHAP, networks use integrated gradients.
Rows are not stratified by label.

Example: uv run python scripts/xai_warn.py --model logreg_embed --seed 95
Writes xai_warn_metrics.csv and xai_warn_importance.npz to
<OUT_ROOT>_<suffix>/tier1_seed_<seed>/metrics/. Rows of other models in these files are kept.
"""

import argparse

import numpy as np
import pandas as pd

from fraud_exp.data.loading import load_fingerprint, load_split_frame, resolve_data_root
from fraud_exp.evaluation.thresholds import select_threshold
from fraud_exp.experiments.config import load_config
from fraud_exp.experiments.layout import load_model, merge_rows, seed_dir
from fraud_exp.experiments.runner import fit_preprocessor
from fraud_exp.models.base import build_model
from fraud_exp.seeding import seed_everything
from fraud_exp.xai.explain import (
    deletion_report,
    global_importance,
    integrated_gradients,
    merge_duplicates,
    sparsity,
    stability,
    tree_shap,
)
from fraud_exp.xai.warn import K_XAI, KS, N_XAI_WARN, XAI_ROW_SEED, pick_warn_and_random
from fraud_exp.zones import BLOCK_FPR, load_scores

TREES = ("lightgbm", "xgboost", "catboost")
XW_SEED = XAI_ROW_SEED + 1

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="logreg_embed")
ap.add_argument("--seed", type=int, default=95)
ap.add_argument("--out-root", default=None, help="OUT_ROOT of the layout (env OUT_ROOT)")
ap.add_argument("--run-suffix", default=None, help="RUN_SUFFIX of the layout (env RUN_SUFFIX)")
a = ap.parse_args()

name = a.model
seed_everything(a.seed, True)
d = load_config([])["data"]
split_dir = resolve_data_root(d["data_root"]) / d["split_subdir"]
train, val, test = (load_split_frame(split_dir, s) for s in ("train", "val", "test"))
y_va, y_te = val["isFraud"].to_numpy(), test["isFraud"].to_numpy()
day_te = (test["TransactionDT"].to_numpy() // 86400).astype(int)


def fold(attr: np.ndarray, names: list[str], ind_src: dict, order: list[str]) -> np.ndarray:
    """Add the attribution of each missing indicator to the numeric column it was built from."""
    df = pd.DataFrame(attr, columns=names)
    for ind, src in ind_src.items():
        if ind in df:
            df[src] = df[src] + df.pop(ind)
    return df[order].to_numpy()


d_out = seed_dir(a.seed, a.out_root, a.run_suffix)
out = d_out / "metrics"
cfg = load_config([f"model={name}", f"seed={a.seed}"])
cfg.update(_dataset_id=load_fingerprint(split_dir).get("id", "unknown"),   # key of the prep cache
           out_root=a.out_root, run_suffix=a.run_suffix)
pre = fit_preprocessor(cfg, train)
model = build_model(cfg["model"], a.seed)
load_model(model, name, d_out)
ds_tr, ds_te = pre.transform(train, "train"), pre.transform(test, "test")
cols = list(ds_te.X.columns)
is_tree = name in TREES
order = pre.cat_cols + pre.num_cols        # feature order of the folded attributions
X_all = ds_te.X.to_numpy("float32")

# Zones from the saved scores: t_block frozen on validation, WARN from the test scores
sv = load_scores(d_out, name, "val", len(val))
st = load_scores(d_out, name, "test", len(test))
t_block = select_threshold(y_va, sv, "recall_at_fpr", BLOCK_FPR)["threshold"]
w_pick, r_pick, n_warn = pick_warn_and_random(st, day_te, t_block, XW_SEED, K_XAI, N_XAI_WARN)

# Baseline: numerics -> train median, category -> unknown (NaN for trees, code 0 for nets)
n_cat = len(pre.cat_cols)
bg_src = ds_tr.X.to_numpy("float32")
if is_tree:
    base = np.r_[np.full(n_cat, np.nan), [pre.medians[c] for c in pre.num_cols]].astype("float32")
else:
    n_num = len(pre.num_cols)
    base = np.r_[np.zeros(n_cat), np.median(bg_src[:50_000, n_cat:n_cat + n_num], axis=0),
                 np.zeros(len(pre.ind_cols))].astype("float32")
bg = bg_src[np.random.default_rng(XAI_ROW_SEED).choice(
    len(bg_src), size=min(20_000, len(bg_src)), replace=False)]
del ds_tr


def predict(A):
    return model.predict_proba(pd.DataFrame(A, columns=cols) if is_tree else A.astype("float32"))


rows, imps = [], {}
for sample, ix in (("warn", w_pick), ("random", r_pick)):
    X_ = X_all[ix]
    if is_tree:
        attr = tree_shap(model.clf, ds_te.X.iloc[ix], name, getattr(model, "cat_cols", None))
    else:
        attr = integrated_gradients(model.net, X_, base, steps=32, device=model.device)
    attr_feat = merge_duplicates(attr if is_tree else fold(attr, cols, pre.ind_src, order), order)
    dele = deletion_report(predict, X_, attr, base, ks=KS, seed=XW_SEED)
    dele_m = deletion_report(predict, X_, attr, base, ks=KS, seed=XW_SEED, background=bg)
    stab = stability(attr, top_k=20, seed=XW_SEED)
    imp = global_importance(attr_feat)
    rows.append(dict(
        model=name, sample=sample, warn_rows_total=n_warn, n_rows=len(ix),
        fraud_rate=float(y_te[ix].mean()), faithfulness_gain=dele["faithfulness_gain"],
        faithfulness_gain_marginal=dele_m["faithfulness_gain"],
        comprehensiveness=dele["comprehensiveness"], sufficiency=dele["sufficiency"],
        stability_spearman=stab["split_half_spearman"],
        stability_top20_jaccard=stab["top_k_jaccard"], features_for_80pct=sparsity(imp, 0.8)))
    imps[sample] = imp
print(f"{name}: WARN rows {n_warn:,}, explained {len(w_pick)}", flush=True)

tab = pd.DataFrame(rows)
merge_rows(out / "xai_warn_metrics.csv", tab, name)
npz = out / "xai_warn_importance.npz"
old = dict(np.load(npz)) if npz.exists() else {}
old.update({f"{name}__{sample}": v for sample, v in imps.items()})
np.savez_compressed(npz, **{**old, "k": np.array(K_XAI), "row_seed": np.array(XW_SEED)})

feats = order
print(f"\nK = {K_XAI}. The two samples have different fraud rates, read metrics with fraud_rate.")
print(tab.set_index("sample").drop(columns="model").round(4).T.to_string())
print("\nTop 10 features by mean |attribution| on the WARN sample:")
for i in np.argsort(-imps["warn"])[:10]:
    print(f"  {feats[i]:24s} {imps['warn'][i]:.4f}")
print(f"\nFiles in {out}")
