"""Which test rows to explain for the WARN zone. Same rule as the Tier 1 notebook.

WARN = the K highest scores of each day among the rows that are not BLOCK (zone_masks).
Control = the same number of rows drawn at random from the whole test set.
Neither sample is stratified by label, so the fraud rate of the two samples differs.
"""

from __future__ import annotations

import numpy as np

from fraud_exp.evaluation.review_budget import zone_masks

K_XAI, N_XAI_WARN = 300, 1000
KS = (0, 1, 2, 5, 10, 20, 50)    # numbers of replaced features in the deletion test
XAI_ROW_SEED = 0                 # separate from the training seed, so every seed uses the same rows


def pick_warn_and_random(score, day_ids, t_block: float, seed: int, k: int = K_XAI,
                         n: int = N_XAI_WARN) -> tuple[np.ndarray, np.ndarray, int]:
    """Sorted row indices of a WARN sample and a random control of the same size, and |WARN|.

    Each model has its own WARN set, so the rows differ between models and between seeds.
    """
    _, warn, _ = zone_masks(np.asarray(score, dtype=float), day_ids, k, t_block)
    warn_ix = np.flatnonzero(warn)
    rng = np.random.default_rng(seed)
    w_pick = np.sort(rng.choice(warn_ix, size=min(n, len(warn_ix)), replace=False))
    r_pick = np.sort(rng.choice(len(score), size=len(w_pick), replace=False))
    return w_pick, r_pick, int(warn.sum())


def pick_fixed_sample(y, seed: int = XAI_ROW_SEED, n: int = 1000, n_fraud: int = 300) -> np.ndarray:
    """Sorted row indices of a label based test sample: up to n_fraud fraud rows plus random
    non-fraud rows, n rows in total. The seed is separate from the training seed, so every
    training seed explains exactly the same rows."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    fraud_pick = rng.choice(np.flatnonzero(y == 1), size=min(n_fraud, int((y == 1).sum())),
                            replace=False)
    rest = rng.choice(np.flatnonzero(y == 0), size=max(n - len(fraud_pick), 0), replace=False)
    return np.sort(np.concatenate([fraud_pick, rest]))
