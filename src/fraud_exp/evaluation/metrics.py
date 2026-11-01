"""The single metrics implementation shared by every model.

Names:
  average_precision  sklearn step-wise AP. This is the primary ranking metric.
  pr_auc_trapz       trapezoidal area under the PR curve. Differs from AP.
  roc_auc            area under ROC.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


class SingleClassError(ValueError):
    pass


def _check(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("y_true and y_score must be 1-D and the same length")
    if np.isnan(p).any():
        raise ValueError("NaN in predicted probabilities")
    return y, p


def threshold_free_metrics(y, p) -> dict[str, float]:
    y, p = _check(y, p)
    if len(np.unique(y)) < 2:
        raise SingleClassError("Only one class present. Ranking metrics are undefined.")
    prec, rec, _ = precision_recall_curve(y, p)
    return {
        "average_precision": float(average_precision_score(y, p)),
        "pr_auc_trapz": float(auc(rec, prec)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def threshold_metrics(y, p, threshold: float) -> dict[str, float]:
    y, p = _check(y, p)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 else 0.0,
        "fpr": float(fp / max(fp + tn, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def expected_calibration_error(y, p, n_bins: int = 15) -> float:
    y, p = _check(y, p)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def evaluate(y, p, threshold: float | None = None) -> dict[str, float]:
    """Threshold-free metrics, plus threshold-dependent ones when a threshold is given."""
    out = threshold_free_metrics(y, p)
    if threshold is not None:
        out.update(threshold_metrics(y, p, threshold))
    return out


def average_precision_score_safe(y, p) -> float:
    """AP for per-epoch monitoring. Uses the same implementation as threshold_free_metrics."""
    return threshold_free_metrics(y, p)["average_precision"]
