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


def _concat(frames: list) -> pd.DataFrame:
    cols = [ID_COL, TIME_COL, TARGET, "card1", "addr1", "D1"]
    return pd.concat([d[cols] for d in frames], ignore_index=True)


def _uid(allf: pd.DataFrame) -> np.ndarray:
    """uid of every row, -1 when card1, addr1 or D1 is missing."""
    anchor = np.floor(allf[TIME_COL].to_numpy() / 86400) - allf["D1"].to_numpy()
    base = pd.DataFrame({"card1": allf["card1"].to_numpy(), "addr1": allf["addr1"].to_numpy(),
                         "anchor": anchor})
    gid = base.groupby(list(base.columns), dropna=False).ngroup().to_numpy("int64")
    return np.where(base.notna().all(axis=1).to_numpy(), gid, -1)


def test_entities(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Card entity of every test row. A row without uid is its own entity (a virtual card)."""
    uid = _uid(_concat([train, val, test]))[len(train) + len(val):]
    return np.where(uid < 0, -1 - np.arange(len(uid)), uid)


def _status_of_last(frames: list, y_last: np.ndarray) -> np.ndarray:
    """Card group of every row of the last frame. Earlier frames give the history and the labels.

    The anchor is the first time of the last frame. Only labels before the anchor are used.
    """
    allf = _concat(frames)
    n_before = len(allf) - len(y_last)
    uid = _uid(allf)
    # earlier transactions of the same uid, ordered by (TransactionDT, TransactionID)
    order = np.lexsort((allf[ID_COL].to_numpy(), allf[TIME_COL].to_numpy()))
    cnt = np.empty(len(allf), dtype="int64")
    cnt[order] = pd.Series(uid[order]).groupby(uid[order]).cumcount().to_numpy()
    t, y = allf[TIME_COL].to_numpy(), allf[TARGET].to_numpy()
    status = card_status(uid, y, t, cnt, start=int(t[n_before:].min()))[n_before:]
    assert (y[n_before:] == y_last).all(), "rows are not in the same order as the labels"
    return status


def assign_card_status(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                       y_te: np.ndarray) -> np.ndarray:
    """Card group of every test row, in the row order of the test frame."""
    return _status_of_last([train, val, test], y_te)


def assign_card_status_val(train: pd.DataFrame, val: pd.DataFrame, y_va: np.ndarray) -> np.ndarray:
    """Card group of every validation row. Only train labels are known at the start of validation.

    Used to choose a model on validation without reading the test set.
    """
    return _status_of_last([train, val], y_va)
