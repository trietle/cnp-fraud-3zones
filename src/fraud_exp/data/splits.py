"""Chronological split on TransactionDT."""

from __future__ import annotations

import numpy as np
import pandas as pd

TIME_COL = "TransactionDT"
SECONDS_PER_DAY = 86400


def _tie_safe_cut(times: np.ndarray, idx: int) -> int:
    """Move the cut forward so rows with equal time never straddle it."""
    while 0 < idx < len(times) and times[idx] == times[idx - 1]:
        idx += 1
    return idx


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    gap_days: float = 0.0,
    time_col: str = TIME_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sort by time (stable) and cut into train/val/test.

    gap_days drops rows between consecutive parts to limit delayed-label leakage.
    """
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError("train_frac + val_frac must be < 1")
    df = df.sort_values(time_col, kind="stable").reset_index(drop=True)
    t = df[time_col].to_numpy()
    n = len(df)
    c1 = _tie_safe_cut(t, int(n * train_frac))
    c2 = _tie_safe_cut(t, int(n * (train_frac + val_frac)))
    gap = gap_days * SECONDS_PER_DAY
    train = df.iloc[:c1]
    val = df.iloc[c1:c2]
    test = df.iloc[c2:]
    if gap > 0:
        val = val[val[time_col] >= train[time_col].max() + gap]
        prev_max = val[time_col].max() if len(val) else train[time_col].max()
        test = test[test[time_col] >= prev_max + gap]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
