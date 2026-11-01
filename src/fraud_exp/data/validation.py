"""Automated data integrity checks. Raise on any violation."""

from __future__ import annotations

import pandas as pd

ID_COL = "TransactionID"
TARGET = "isFraud"
TIME_COL = "TransactionDT"


class DataIntegrityError(AssertionError):
    pass


def check_splits(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, max_rate_drift: float = 0.5
) -> dict:
    parts = {"train": train, "val": val, "test": test}
    for n, p in parts.items():
        if len(p) == 0:
            raise DataIntegrityError(f"{n} split is empty")
        if p[ID_COL].duplicated().any():
            raise DataIntegrityError(f"duplicate {ID_COL} inside {n}")
        if p[TARGET].nunique() < 2:
            raise DataIntegrityError(f"{n} has a single class")
    names = list(parts)
    for i in range(3):
        for j in range(i + 1, 3):
            if set(parts[names[i]][ID_COL]) & set(parts[names[j]][ID_COL]):
                raise DataIntegrityError(f"{ID_COL} overlap {names[i]}/{names[j]}")
    if not (
        train[TIME_COL].max() <= val[TIME_COL].min()
        and val[TIME_COL].max() <= test[TIME_COL].min()
    ):
        raise DataIntegrityError("splits are not chronological")
    if (train[TIME_COL].max() == val[TIME_COL].min()) or (
        val[TIME_COL].max() == test[TIME_COL].min()
    ):
        raise DataIntegrityError("equal timestamps straddle a split boundary")
    if not (set(train.columns) == set(val.columns) == set(test.columns)):
        raise DataIntegrityError("feature schema differs between splits")
    base = train[TARGET].mean()
    for n in ("val", "test"):
        r = parts[n][TARGET].mean()
        if abs(r - base) / max(base, 1e-12) > max_rate_drift * 10:
            raise DataIntegrityError(f"{n} fraud rate {r:.4f} far from train {base:.4f}")
    return {n: {"rows": len(p), "fraud_rate": float(p[TARGET].mean())} for n, p in parts.items()}


def check_features_no_target(feature_names: list[str]) -> None:
    bad = {TARGET} & set(feature_names)
    if bad:
        raise DataIntegrityError(f"target in features: {bad}")
