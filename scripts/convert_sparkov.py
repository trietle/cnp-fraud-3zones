"""Convert the Sparkov CSVs to the IEEE-CIS raw file format, so the pipeline runs unchanged.

Reads fraudTrain.csv and fraudTest.csv from <OUT_ROOT>/datasets/sparkov/ and writes
train_transaction.csv and train_identity.csv to the same folder. Then build the split with
    OUT_ROOT=./sparkov_out uv run python scripts/prepare_data.py --raw-subdir sparkov

Column mapping (the five names the pipeline needs, plus the uid parts):
    TransactionID   row number after sorting by time
    isFraud         is_fraud
    TransactionDT   unix_time minus its minimum, in seconds
    TransactionAmt  amt
    card1           cc_num
    addr1           constant 1, so that uid = card (uid = card1 + addr1 + (day - D1))
    D1              days since the first transaction of the card, so day - D1 is constant per
                    card. It uses only the first transaction, which is never in the future.
Features kept: category, merchant, gender, city, state, zip, lat, long, city_pop, job,
merch_lat, merch_long and age (years at the transaction). Dropped: first, last, street, trans_num
(identifiers), dob (replaced by age), the two time columns (the protocol uses no time feature)
and the row index.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from fraud_exp.data.loading import ID_COL, TARGET, TIME_COL, resolve_data_root

NEEDED = ["trans_date_trans_time", "cc_num", "merchant", "category", "amt", "gender", "city",
          "state", "zip", "lat", "long", "city_pop", "job", "dob", "unix_time", "merch_lat",
          "merch_long", "is_fraud"]
KEEP = ["category", "merchant", "gender", "city", "state", "zip", "lat", "long", "city_pop",
        "job", "merch_lat", "merch_long"]

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default=None)
a = ap.parse_args()
folder = resolve_data_root(a.data_root) / "sparkov"

df = pd.concat([pd.read_csv(folder / f) for f in ("fraudTrain.csv", "fraudTest.csv")],
               ignore_index=True)
missing = [c for c in NEEDED if c not in df.columns]
if missing:
    raise SystemExit(f"[ERROR] Missing columns: {missing}")
df = df.sort_values("unix_time", kind="stable").reset_index(drop=True)

out = pd.DataFrame({ID_COL: np.arange(len(df)), TARGET: df["is_fraud"].astype(int),
                    TIME_COL: df["unix_time"] - df["unix_time"].min(),
                    "TransactionAmt": df["amt"], "card1": df["cc_num"], "addr1": 1})
day = out[TIME_COL] // 86400
out["D1"] = day - day.groupby(df["cc_num"]).transform("min")
out = pd.concat([out, df[KEEP]], axis=1)
out["age"] = (pd.to_datetime(df["trans_date_trans_time"]) - pd.to_datetime(df["dob"])
              ).dt.days / 365.25

out.to_csv(folder / "train_transaction.csv", index=False)
pd.DataFrame({ID_COL: out[ID_COL]}).to_csv(folder / "train_identity.csv", index=False)
print(f"rows {len(out):,} | fraud rate {out[TARGET].mean():.4f} | cards {out['card1'].nunique():,}"
      f" | span {out[TIME_COL].max() / 86400:.1f} days | columns {out.shape[1]}")
print(f"[OK] Files in {folder}")
