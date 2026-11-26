"""Settings and score loading shared by the zone scripts.

The dev stage of run_baseline.py writes tier1_seed_<seed>/preds/<model>_val.npy.
The final stage writes tier1_seed_<seed>/preds/<model>_test.npy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fraud_exp.experiments.layout import preds_path

BLOCK_FPR = 0.001                             # BLOCK threshold: FPR on validation
FPR_TARGETS = (0.001, 0.005, 0.01, 0.05)      # recall-at-FPR table
K_GRID = (30, 50, 100, 300, 500, 1000)        # WARN rows per day (daily review capacity)
EXPERT_P_LOW = 0.7                            # lowest probability that the expert recognises a fraud


def load_scores(d: Path, model: str, split: str, n_rows: int) -> np.ndarray:
    """Scores of one model on one split. The row count must match the split."""
    path = preds_path(d, model, split)
    if not path.exists():
        hint = " Run the same command with stage=final final_eval=true." if split == "test" else ""
        raise FileNotFoundError(f"{path} not found.{hint}")
    scores = np.load(path)
    if len(scores) != n_rows:
        raise ValueError(f"{path} has {len(scores)} rows but the {split} split has {n_rows}.")
    return scores
