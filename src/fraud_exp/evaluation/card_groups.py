"""Four card groups of the test rows, used to describe results only.

uid = card1 + addr1 + (day - D1). A row has no uid when card1, addr1 or D1 is missing.
Groups are assigned at the start of the test period:
    known fraud card  the uid had a labelled fraud before the test period
    seen, no fraud    an earlier transaction of the uid exists, but no fraud before the test period
    new uid           no earlier transaction of the uid
    no uid            card1, addr1 or D1 is missing
The groups read labels, so they describe results and never feed a model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_exp.data.loading import ID_COL, TARGET, TIME_COL

CARD_STATUS = ("known fraud card", "seen, no fraud", "new uid", "no uid")
# rows and fraud of each group on the test split of the reference experiments
EXPECTED = {"known fraud card": (680, 423), "seen, no fraud": (35798, 473),
            "new uid": (16076, 362), "no uid": (6500, 955)}
GROUPS = {"Known fraud card": ["known fraud card"], "Seen, no fraud": ["seen, no fraud"],
          "New card": ["new uid"], "No uid": ["no uid"]}


def card_status(uid, y, t, cnt_past, start):
    """known fraud card: the uid had a labelled fraud before `start`.
    seen, no fraud: an earlier transaction but no fraud before `start`.
    new uid: no earlier transaction. no uid: card1, addr1 or D1 is missing."""
    uid, y, t = np.asarray(uid), np.asarray(y), np.asarray(t)
    bad = np.unique(uid[(t < start) & (uid >= 0) & (y == 1)])
    return np.where(uid < 0, CARD_STATUS[3],
                    np.where(np.isin(uid, bad), CARD_STATUS[0],
                             np.where(np.asarray(cnt_past) > 0, CARD_STATUS[1], CARD_STATUS[2])))


def assign_card_status(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                     y_te: np.ndarray) -> np.ndarray:
    """Card group of every test row, in the row order of the test frame."""
    cols = [ID_COL, TIME_COL, TARGET, "card1", "addr1", "D1"]
    allf = pd.concat([d[cols] for d in (train, val, test)], ignore_index=True)
    n_before_test = len(train) + len(val)
    assert len(allf) == n_before_test + len(y_te)
    anchor = np.floor(allf[TIME_COL].to_numpy() / 86400) - allf["D1"].to_numpy()
    base = pd.DataFrame({"card1": allf["card1"].to_numpy(), "addr1": allf["addr1"].to_numpy(),
                         "anchor": anchor})
    gid = base.groupby(list(base.columns), dropna=False).ngroup().to_numpy("int64")
    uid = np.where(base.notna().all(axis=1).to_numpy(), gid, -1)
    # earlier transactions of the same uid, ordered by (TransactionDT, TransactionID)
    order = np.lexsort((allf[ID_COL].to_numpy(), allf[TIME_COL].to_numpy()))
    cnt = np.empty(len(allf), dtype="int64")
    cnt[order] = pd.Series(uid[order]).groupby(uid[order]).cumcount().to_numpy()
    t, y = allf[TIME_COL].to_numpy(), allf[TARGET].to_numpy()
    status = card_status(uid, y, t, cnt, start=int(t[n_before_test:].min()))[n_before_test:]
    assert (y[n_before_test:] == y_te).all(), "test rows are not in the same order as y_te"
    return status
