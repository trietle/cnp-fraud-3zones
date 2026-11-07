"""Attributions and XAI metrics. Self contained so the notebook can embed this file as is.

Attributions are matrices (n_rows, n_features) in log odds space.
    tree_shap            TreeSHAP for LightGBM, XGBoost and CatBoost.
    integrated_gradients Integrated gradients for EmbedNet models, summed back to input features.
    merge_duplicates     adds the attribution of a derived copy (amt_log) to its source column.
Metrics (all model agnostic, use only a predict function):
    deletion_report      faithfulness. Replace the top k attributed features by a baseline.
    stability            split half agreement of the global importance.
    sparsity             number of features that carry a share of the total importance.
    rank_agreement       agreement of two global importances (Spearman and top k overlap).
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ attributions


def tree_shap(model, X, kind: str, cat_cols=None) -> np.ndarray:
    """SHAP values in log odds for a fitted tree model. kind: lightgbm, xgboost or catboost."""
    if kind == "catboost":
        from catboost import Pool

        Xc = X.copy()
        for c in cat_cols or []:
            Xc[c] = Xc[c].fillna(-1).astype("int64")
        sv = model.get_feature_importance(Pool(Xc, cat_features=list(cat_cols or [])),
                                          type="ShapValues")
        return np.asarray(sv)[:, :-1]            # last column is the expected value
    import shap

    booster = model.booster_ if kind == "lightgbm" else model.get_booster()
    if kind == "xgboost":
        # The saved booster keeps the trees after the best iteration, but predict_proba uses only
        # the first best_iteration + 1. Explain the same trees that give the score.
        booster = booster[: model.best_iteration + 1]
    sv = shap.TreeExplainer(booster).shap_values(X)
    if isinstance(sv, list):                     # older shap returns one array per class
        sv = sv[-1]
    return np.asarray(sv)


def integrated_gradients(net, X: np.ndarray, baseline: np.ndarray, steps: int = 32,
                         batch: int = 512, device="cpu") -> np.ndarray:
    """Integrated gradients of the logit with respect to the embedded vector net.front(x).

    Codes cannot be differentiated, so the path runs in embedding space from the baseline row
    to the input row. Attributions of all columns that come from one input feature (the
    embedding dims of a category, the PLR dims of a numeric) are summed. Returns (n, features).
    """
    import torch

    net.eval()
    span = torch.as_tensor(net.span_index(), device=device)
    n_feat = int(span.max()) + 1
    base = torch.as_tensor(np.asarray(baseline, dtype="float32"), device=device)[None]
    out = []
    for i in range(0, len(X), batch):
        x = torch.as_tensor(np.asarray(X[i:i + batch], dtype="float32"), device=device)
        with torch.no_grad():
            z, z0 = net.front(x), net.front(base).expand(len(x), -1)
        grad_sum = torch.zeros_like(z)
        for a in np.linspace(1 / steps, 1.0, steps):
            za = (z0 + float(a) * (z - z0)).requires_grad_(True)
            (g,) = torch.autograd.grad(net.body(za).sum(), za)   # leaves parameter grads alone
            grad_sum += g
        ig = (z - z0) * grad_sum / steps
        agg = torch.zeros(len(x), n_feat, device=device).index_add_(1, span, ig)
        out.append(agg.detach().cpu().numpy())
    return np.concatenate(out)


DUPLICATE_FEATURES = {"amt_log": "TransactionAmt"}   # derived copy -> source column


def merge_duplicates(attr: np.ndarray, names: list[str]) -> np.ndarray:
    """Add the attribution of a derived copy to its source column and set the copy to zero.

    amt_log is log(1 + TransactionAmt). Trees split on both in the same way, and the networks get
    the same column twice after log1p and the quantile transform. The attribution of the amount
    is then split between two columns. The shape and the column order stay the same.
    """
    out = np.array(attr, dtype="float64", copy=True)
    for copy, src in DUPLICATE_FEATURES.items():
        if copy in names and src in names:
            i, j = names.index(src), names.index(copy)
            out[:, i] += out[:, j]
            out[:, j] = 0.0
    return out


# ------------------------------------------------------------------ metrics


def global_importance(attr: np.ndarray) -> np.ndarray:
    return np.abs(attr).mean(axis=0)


def _rank_pos(attr: np.ndarray) -> np.ndarray:
    """Position of every feature in the descending |attribution| order of its row."""
    return np.argsort(np.argsort(-np.abs(attr), axis=1), axis=1)


def deletion_report(predict_fn, X: np.ndarray, attr: np.ndarray, baseline: np.ndarray,
                    ks=(0, 1, 2, 5, 10, 20, 50), seed: int = 0,
                    background: np.ndarray | None = None, n_draws: int = 3) -> dict:
    """Faithfulness by deletion. For each k the top k attributed features of every row are
    replaced by the baseline value. The score is the mean absolute change of the predicted
    probability, |p(x) - p(x with top k replaced)|, averaged over rows.

    This is compared with replacing k random features. A faithful attribution changes the
    prediction more than random does. Reported:
        change_auc / change_auc_random   area under the change curve over k, higher is better
        faithfulness_gain                change_auc - change_auc_random, positive is better
        comprehensiveness                change when the top k are removed (k = 10), higher
        sufficiency                      change when only the top k are kept (k = 10), lower

    By default a replaced feature gets the fixed baseline value, which can build rows that never
    occur in the data (out of distribution). With `background` (rows from the training data, same
    columns as X) a replaced feature instead gets the value of that feature in a random
    background row, drawn independently per row and feature. Each draw is a realistic value of
    that feature. The change is averaged over n_draws draws, and the same draws are used for the
    top k and the random choice so the two stay paired.
    """
    X = np.asarray(X, dtype="float32")
    rng = np.random.default_rng(seed)
    top = _rank_pos(attr)
    rand = np.argsort(np.argsort(rng.random(attr.shape), axis=1), axis=1)
    ks = [k for k in ks if k <= X.shape[1]]
    p0 = predict_fn(X)
    if background is None:
        bases = [np.asarray(baseline, dtype="float32")[None]]
    else:
        bg, rng_bg = np.asarray(background, dtype="float32"), np.random.default_rng(seed + 1)
        cols = np.arange(X.shape[1])
        bases = [bg[rng_bg.integers(0, len(bg), size=X.shape), cols] for _ in range(n_draws)]

    def change(mask_keep_base):
        return float(np.mean([np.abs(p0 - predict_fn(np.where(mask_keep_base, b, X))).mean()
                              for b in bases]))

    d_top = [change(top < k) for k in ks]
    d_rand = [change(rand < k) for k in ks]
    k10 = 10 if 10 in ks else ks[-1]
    area = lambda ys: float(np.trapezoid(ys, ks) / max(ks[-1] - ks[0], 1))  # noqa: E731
    return {"ks": ks, "change_top": d_top, "change_random": d_rand,
            "change_auc": area(d_top), "change_auc_random": area(d_rand),
            "faithfulness_gain": area(d_top) - area(d_rand),
            "comprehensiveness": d_top[ks.index(k10)],
            "comprehensiveness_random": d_rand[ks.index(k10)],
            "sufficiency": change(top >= k10), "k_main": k10}


def stability(attr: np.ndarray, top_k: int = 20, repeats: int = 5, seed: int = 0) -> dict:
    """Split half agreement of the global importance over random halves of the rows."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    rho, jac = [], []
    for _ in range(repeats):
        idx = rng.permutation(len(attr))
        a = global_importance(attr[idx[: len(idx) // 2]])
        b = global_importance(attr[idx[len(idx) // 2:]])
        rho.append(spearmanr(a, b).statistic)
        ta, tb = set(np.argsort(-a)[:top_k]), set(np.argsort(-b)[:top_k])
        jac.append(len(ta & tb) / len(ta | tb))
    return {"split_half_spearman": float(np.nanmean(rho)), "top_k_jaccard": float(np.mean(jac)),
            "top_k": top_k}


def sparsity(importance: np.ndarray, mass: float = 0.8) -> int:
    """Smallest number of features that carry `mass` of the total importance."""
    v = np.sort(np.asarray(importance))[::-1]
    c = np.cumsum(v) / max(v.sum(), 1e-12)
    return int(np.searchsorted(c, mass) + 1)


def rank_agreement(imp_a: np.ndarray, imp_b: np.ndarray, top_k: int = 20) -> dict:
    from scipy.stats import spearmanr

    ta, tb = set(np.argsort(-imp_a)[:top_k]), set(np.argsort(-imp_b)[:top_k])
    return {"spearman": float(spearmanr(imp_a, imp_b).statistic),
            "top_k_overlap": len(ta & tb) / top_k}
