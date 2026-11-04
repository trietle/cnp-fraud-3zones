"""Raw IEEE-CIS loading, split preparation and processed-split loading."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_exp.data.splits import temporal_split

ID_COL = "TransactionID"
TARGET = "isFraud"
TIME_COL = "TransactionDT"
SPLITS = ("train", "val", "test")


def resolve_data_root(data_root: str | None = None) -> Path:
    from fraud_exp.experiments.layout import data_root as default_data_root

    root = os.environ.get("FRAUD_DATA_ROOT") or data_root or default_data_root()
    return Path(root).expanduser().resolve()


@dataclass
class Dataset:
    X: pd.DataFrame
    y: np.ndarray
    ids: np.ndarray
    name: str = ""
    cat_cardinalities: list[int] | None = None   # set when the first columns are embedding codes
    n_indicators: int = 0                        # trailing 0/1 missing indicator columns
    cat_columns: list[str] | None = None         # ordinal code columns (encoding="ordinal")

    def __len__(self) -> int:
        return len(self.y)


def load_raw(raw_dir: Path) -> pd.DataFrame:
    tr = raw_dir / "train_transaction.csv"
    idt = raw_dir / "train_identity.csv"
    for p in (tr, idt):
        if not p.exists():
            raise FileNotFoundError(f"Missing raw file {p}. Set data_root or FRAUD_DATA_ROOT.")
    return pd.read_csv(tr).merge(pd.read_csv(idt), on=ID_COL, how="left")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_splits(
    raw_dir: Path,
    out_dir: Path,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    gap_days: float = 0.0,
    force: bool = False,
) -> dict:
    """Build raw (unencoded) split parquet files and a fingerprint. Never overwrites by default."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = [out_dir / f"{s}.parquet" for s in SPLITS if (out_dir / f"{s}.parquet").exists()]
    if existing and not force:
        raise FileExistsError(f"Split files exist in {out_dir}. Use force=True to overwrite.")
    df = load_raw(raw_dir)
    parts = dict(zip(SPLITS, temporal_split(df, train_frac, val_frac, gap_days), strict=True))
    from fraud_exp.data.validation import check_splits

    check_splits(parts["train"], parts["val"], parts["test"])
    fp = {
        "protocol": "temporal",
        "train_frac": train_frac,
        "val_frac": val_frac,
        "gap_days": gap_days,
        "splits": {},
    }
    for name, part in parts.items():
        path = out_dir / f"{name}.parquet"
        part.to_parquet(path, index=False)
        fp["splits"][name] = {
            "rows": len(part),
            "fraud_rate": float(part[TARGET].mean()),
            "t_min": int(part[TIME_COL].min()),
            "t_max": int(part[TIME_COL].max()),
            "sha256": file_sha256(path),
        }
    fp["id"] = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:12]
    (out_dir / "fingerprint.json").write_text(json.dumps(fp, indent=2))
    return fp


def load_fingerprint(split_dir: Path) -> dict:
    return json.loads((split_dir / "fingerprint.json").read_text())


def load_split_frame(split_dir: Path, name: str) -> pd.DataFrame:
    path = split_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_data.py first.")
    return pd.read_parquet(path)
