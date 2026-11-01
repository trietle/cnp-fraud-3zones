"""Settings and file lookup shared by the zone scripts.

run_baseline.py writes, for every run key `<model>_<variant>_<hash>_s<seed>`:
    results/frozen/<key>.json                            frozen threshold and model_dir
    results/predictions/<key>/predictions_val.parquet    written by the dev stage
    results/predictions/<key>/predictions_test.parquet   written by the final stage
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

BLOCK_FPR = 0.001                             # BLOCK threshold: FPR on validation
FPR_TARGETS = (0.001, 0.005, 0.01, 0.05)      # recall-at-FPR table
K_GRID = (30, 50, 100, 300, 500, 1000)        # WARN rows per day (daily review capacity)


def find_frozen(results_dir: Path, model: str, variant: str, seed: int) -> Path:
    """The frozen record of one model and seed. Fails when it is missing or ambiguous."""
    hits = sorted(Path(results_dir, "frozen").glob(f"{model}_{variant}_*_s{seed}.json"))
    if not hits:
        raise FileNotFoundError(
            f"No dev run for {model} variant={variant} seed={seed} in {results_dir}/frozen. "
            f"Run: uv run python scripts/run_baseline.py model={model} "
            f"variant={variant} seed={seed}")
    if len(hits) > 1:
        raise RuntimeError(f"{len(hits)} configs match {model} {variant} s{seed}: "
                           f"{[h.name for h in hits]}. Remove old ones or use another results_dir.")
    return hits[0]


def load_scores(results_dir: Path, key: str, split: str) -> pd.DataFrame:
    path = Path(results_dir, "predictions", key, f"predictions_{split}.parquet")
    if not path.exists():
        hint = " Run the same command with stage=final final_eval=true." if split == "test" else ""
        raise FileNotFoundError(f"{path} not found.{hint}")
    return pd.read_parquet(path)
