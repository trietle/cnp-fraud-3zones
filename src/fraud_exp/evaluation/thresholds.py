"""Threshold selection. Callers must pass VALIDATION arrays only.

The functions take (y, p) and have no notion of splits, so the experiment runner
is responsible for passing validation data. The TestGate refuses test access
before a frozen threshold exists.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from fraud_exp.evaluation.metrics import SingleClassError, threshold_metrics

STRATEGIES = ("fixed", "max_f1", "max_mcc", "recall_at_precision", "precision_at_recall",
              "recall_at_fpr")


def _candidates(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    if len(np.unique(y)) < 2:
        raise SingleClassError("Cannot select a threshold from a single-class set")
    _, _, thr = precision_recall_curve(y, p)
    return thr


def select_threshold(y, p, strategy: str = "max_f1", value: float | None = None) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if strategy == "fixed":
        t = 0.5 if value is None else float(value)
        return {"strategy": strategy, "threshold": t, "feasible": True}
    thr = _candidates(y, p)
    if strategy == "max_f1":
        # Exact rule of the Colab notebook: every PR curve threshold is a candidate.
        prec, rec, thr = precision_recall_curve(y, p)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        i = int(np.argmax(f1[:-1]))
        return {"strategy": strategy, "threshold": float(thr[i]), "feasible": True,
                "f1": float(f1[i])}
    if strategy == "max_mcc":
        key = "mcc"
        if len(thr) > 2000:
            thr = np.unique(np.quantile(p, np.linspace(0, 1, 2000)))
        scores = np.array([threshold_metrics(y, p, t)[key] for t in thr])
        return {"strategy": strategy, "threshold": float(thr[scores.argmax()]),
                "feasible": True, key: float(scores.max())}
    if strategy in ("recall_at_precision", "precision_at_recall"):
        if value is None:
            raise ValueError(f"{strategy} needs a target value")
        prec, rec, thr = precision_recall_curve(y, p)
        prec, rec = prec[:-1], rec[:-1]
        if strategy == "recall_at_precision":
            ok = prec >= value
            best = np.where(ok)[0][rec[ok].argmax()] if ok.any() else None
        else:
            ok = rec >= value
            best = np.where(ok)[0][prec[ok].argmax()] if ok.any() else None
        if best is None:
            return {"strategy": strategy, "threshold": 0.5, "feasible": False, "target": value}
        return {"strategy": strategy, "threshold": float(thr[best]), "feasible": True,
                "target": value}
    if strategy == "recall_at_fpr":
        # Lowest threshold whose false positive rate on y is still <= value.
        if value is None or not 0 < value < 1:
            raise ValueError("recall_at_fpr needs a target FPR in (0, 1)")
        fpr, _, thr = roc_curve(y, p, drop_intermediate=False)
        i = np.searchsorted(fpr, value, side="right") - 1
        return {"strategy": strategy, "threshold": float(thr[i]), "feasible": True,
                "target": value}
    raise ValueError(f"unknown strategy {strategy}; choose from {STRATEGIES}")


def freeze(selection: dict, path: Path, run_info: dict) -> Path:
    """Persist the chosen threshold before any test evaluation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**selection, **run_info}, indent=2))
    return path


def threshold_at_fpr(y, p, target: float) -> float:
    """Lowest threshold whose false positive rate on (y, p) is <= target.

    Call with VALIDATION data only. Same rule as the strategy recall_at_fpr of select_threshold.
    drop_intermediate=False keeps every score as a candidate. The default of roc_curve drops the
    points inside a straight segment and can return a higher threshold than the lowest one.
    """
    fpr, _, thr = roc_curve(y, p, drop_intermediate=False)
    return float(thr[np.searchsorted(fpr, target, side="right") - 1])
