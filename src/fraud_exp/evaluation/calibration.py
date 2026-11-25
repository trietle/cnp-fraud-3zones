"""Calibration checks on saved scores: ECE, Brier score, isotonic and Platt scaling.

Calibrators are fit on validation only. The cross fit table fits on one half of validation and
scores the other half, then swaps the halves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def ece(y, p, bins=15):
    """Expected calibration error with equal width bins."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def logit(p):
    """Strictly increasing on [0, 1]. Only scores of exactly 0 or 1 are moved inside (0, 1).

    A wider clip (for example at 1e-6) would tie every score below the clip, so a threshold
    chosen on the calibrated scores could select other rows than on the raw scores.
    """
    p = np.clip(np.asarray(p, dtype=float), np.finfo(float).tiny, np.nextafter(1.0, 0.0))
    return np.log(p) - np.log1p(-p)


def fit_cal(method, y, p):
    """Returns a function that maps raw scores to calibrated scores. method: isotonic or platt."""
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y).predict
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)   # Platt
    return lambda q: lr.predict_proba(logit(q).reshape(-1, 1))[:, 1]


def scores(y, p):
    return dict(ece=ece(y, p), brier=brier_score_loss(y, p),
                pr_auc=average_precision_score(y, p), roc_auc=roc_auc_score(y, p))


def crossfit_table(y_va, val_scores: dict) -> pd.DataFrame:
    """ECE, Brier and PR AUC before and after isotonic and Platt scaling, per model.

    val_scores is {model: validation scores}. Validation is split into its first and second
    half (the frame is sorted by time). The calibrator is fit on one half and scored on the
    other half, then the halves swap, and the two results are averaged.
    """
    half = len(y_va) // 2
    folds = [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]
    rows = []
    for name, p in val_scores.items():
        p = p.astype(float)
        for method in ["isotonic", "platt"]:
            before, after = [], []
            for fit_ix, eval_ix in folds:
                cal = fit_cal(method, y_va[fit_ix], p[fit_ix])
                before.append(scores(y_va[eval_ix], p[eval_ix]))
                after.append(scores(y_va[eval_ix], np.clip(cal(p[eval_ix]), 0, 1)))

            def mean(rs, k):
                return float(np.mean([x[k] for x in rs]))

            rows.append(dict(model=name, method=method,
                             ece_before=mean(before, "ece"), ece_after=mean(after, "ece"),
                             brier_before=mean(before, "brier"), brier_after=mean(after, "brier"),
                             pr_auc_before=mean(before, "pr_auc"),
                             pr_auc_after=mean(after, "pr_auc")))
    return pd.DataFrame(rows).set_index(["model", "method"])
