"""Which test rows to explain for the WARN zone. Same rule as the Tier 1 notebook.

WARN = the K highest scores of each day among the rows that are not BLOCK (zone_masks).
Control = the same number of rows drawn at random from the whole test set.
Neither sample is stratified by label, so the fraud rate of the two samples differs.
"""

from __future__ import annotations

import numpy as np

from fraud_exp.evaluation.review_budget import zone_masks

K_XAI, N_XAI_WARN = 300, 1000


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
