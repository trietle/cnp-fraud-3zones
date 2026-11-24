"""Review-budget evaluation: BLOCK / WARN / ALLOW zones under a daily review capacity K.

Everything works on saved scores. A threshold is only ever chosen from validation arrays.
Zones: Block = score >= t_block (frozen on validation at a low FPR alpha). Block is automatic
and does not use review capacity. Warn = the K highest scores of each day among the rows that
are not Block, so a day has at most K Warn rows and block + warn alerts in total.
Allow = everything else.
Block rows are the highest scores of a day, so Block plus Warn is exactly the top (block + k)
rows of that day. Policy A at the same total number of alerts therefore flags the same rows.
What Block changes is who handles them: people review k rows instead of block + k.
Policy A reviews only the K highest scores of each day. Policy B only blocks. Both use the
same K and t_block as the three-zone policy, so the three policies compare at the same budget.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_topk_mask(score, day_ids, k: int) -> np.ndarray:
    """True for the k highest scores of every day. Ties are broken by row order."""
    score, day_ids = np.asarray(score, dtype=float), np.asarray(day_ids)
    out = np.zeros(len(score), dtype=bool)
    for d in np.unique(day_ids):
        idx = np.flatnonzero(day_ids == d)
        if k >= len(idx):
            out[idx] = True
        elif k > 0:
            order = np.argsort(-score[idx], kind="stable")[:k]
            out[idx[order]] = True
    return out


def threshold_at_budget(val_score, val_day_ids, k: int) -> float:
    """Score threshold frozen on validation that gives about k alerts per day there."""
    val_score, val_day_ids = np.asarray(val_score, dtype=float), np.asarray(val_day_ids)
    n_days = len(np.unique(val_day_ids))
    n_alert = int(min(max(round(k * n_days), 1), len(val_score)))
    return float(np.sort(val_score)[::-1][n_alert - 1])


def zone_masks(score, day_ids, k: int, t_block: float):
    """Boolean masks (block, warn, alert). Block does not use the k review slots."""
    score = np.asarray(score, dtype=float)
    block = score >= t_block
    # Warn: top k per day among the rows Block did not take.
    warn = daily_topk_mask(np.where(block, -np.inf, score), day_ids, k) & ~block
    return block, warn, block | warn


def zone_masks_one_per_card(score, day_ids, entity, k: int, t_block: float):
    """Boolean masks (block, warn, alert) with at most one Warn row per card and day.

    Block is the same as in zone_masks. A card that has a Block row on a day is handled that day,
    so none of its rows can be a Warn row on that day. Among the other rows, each card keeps only
    its highest score of the day (ties go to the earlier row), and the k highest of these cards
    are Warn. A day can have fewer than k Warn rows. A row without uid is its own card, so the
    entity of such a row must be unique (see card_groups.test_entities).
    """
    score, day_ids = np.asarray(score, dtype=float), np.asarray(day_ids)
    block = score >= t_block
    df = pd.DataFrame({"d": day_ids, "e": np.asarray(entity), "s": score})
    pairs = pd.MultiIndex.from_frame(df[["d", "e"]])
    blocked_card_day = pairs.isin(pairs[block].unique())
    cand = df[~block & ~blocked_card_day]
    best = cand.loc[cand.groupby(["d", "e"])["s"].idxmax()].sort_index()   # one row per card-day
    top = best.sort_values(["d", "s"], ascending=[True, False], kind="stable").groupby("d").head(k)
    warn = np.zeros(len(df), dtype=bool)
    warn[top.index.to_numpy()] = True
    return block, warn, block | warn


def daily_topn_mask(score, day_ids, n_by_day: dict) -> np.ndarray:
    """True for the n_by_day[day] highest scores of every day. Ties are broken by row order."""
    score, day_ids = np.asarray(score, dtype=float), np.asarray(day_ids)
    out = np.zeros(len(score), dtype=bool)
    for d in np.unique(day_ids):
        idx = np.flatnonzero(day_ids == d)
        n = int(min(n_by_day.get(d, 0), len(idx)))
        if n > 0:
            out[idx[np.argsort(-score[idx], kind="stable")[:n]]] = True
    return out


def zone_metrics(y, score, day_ids, k: int, t_block: float, amount=None) -> dict:
    """Zone table for one model, one seed, one review budget k (Warn rows per day)."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    n_days = len(np.unique(day_ids))
    block, warn, alert = zone_masks(score, day_ids, k, t_block)
    allow = ~alert
    pos, neg = int(y.sum()), int((y == 0).sum())
    topk = daily_topk_mask(score, day_ids, k)             # policy A: review only the top k
    # Policy A with as many alerts per day as the three zones raise. Same rows up to ties.
    days_u = np.unique(day_ids)
    equal_total = daily_topn_mask(
        score, day_ids, {d: int(alert[np.asarray(day_ids) == d].sum()) for d in days_u})
    amt = None if amount is None else np.asarray(amount, dtype=float)
    out = {"k": k, "n_days": n_days, "alerts_per_day": alert.sum() / n_days,
           "recall_block": (block & (y == 1)).sum() / max(pos, 1),
           "recall_warn": (warn & (y == 1)).sum() / max(pos, 1),
           "recall_cum": (alert & (y == 1)).sum() / max(pos, 1),
           "recall_policy_a": (topk & (y == 1)).sum() / max(pos, 1),
           "recall_policy_b": (block & (y == 1)).sum() / max(pos, 1),
           "recall_policy_a_equal_total": (equal_total & (y == 1)).sum() / max(pos, 1),
           "block_false_per_day": (block & (y == 0)).sum() / n_days,
           "fpr_block": (block & (y == 0)).sum() / max(neg, 1),
           "fpr_cum": (alert & (y == 0)).sum() / max(neg, 1),
           "fpr_policy_a": (topk & (y == 0)).sum() / max(neg, 1),
           "precision_block": (y[block].mean() if block.any() else np.nan),
           "precision_warn": (y[warn].mean() if warn.any() else np.nan),
           "precision_cum": (y[alert].mean() if alert.any() else np.nan),
           "block_per_day": block.sum() / n_days, "warn_per_day": warn.sum() / n_days,
           # share of all fraud that slips through, and fraud rate inside Allow
           "slip_rate": (allow & (y == 1)).sum() / max(pos, 1),
           "allow_fraud_rate": (y[allow].mean() if allow.any() else np.nan)}
    if amt is not None:
        out["missed_amount"] = float(amt[allow & (y == 1)].sum())
        out["missed_amount_policy_a"] = float(amt[~topk & (y == 1)].sum())
        out["recall_amount"] = float(amt[alert & (y == 1)].sum() / max(amt[y == 1].sum(), 1e-12))
    return out


def segmented_thresholds(val_y, val_score, val_group, target_fpr: float, threshold_fn) -> dict:
    """One threshold per group, each chosen on validation at the same target FPR.

    threshold_fn(y, score, fpr) is threshold_at_fpr of evaluation.thresholds. Groups with fewer than
    two classes in validation fall back to the global threshold.
    """
    val_y, val_score, val_group = map(np.asarray, (val_y, val_score, val_group))
    out = {"__global__": float(threshold_fn(val_y, val_score, target_fpr))}
    for g in np.unique(val_group):
        m = val_group == g
        out[g] = (float(threshold_fn(val_y[m], val_score[m], target_fpr))
                  if len(np.unique(val_y[m])) == 2 else out["__global__"])
    return out


def apply_segmented(score, group, thresholds: dict) -> np.ndarray:
    """Alert mask using the group's threshold (global threshold for unseen groups)."""
    score, group = np.asarray(score, dtype=float), np.asarray(group)
    t = np.array([thresholds.get(g, thresholds["__global__"]) for g in group])
    return score >= t


def segmented_at_budget(val_y, val_score, val_group, val_day_ids, k: int, threshold_fn) -> dict:
    """Segmented thresholds whose total alerts per day on validation equal k.

    One FPR f is shared by all groups. Bisection on f (validation only), so the segmented
    rule and the global top-k rule spend the same budget and can be compared fairly.
    """
    n_days = len(np.unique(val_day_ids))
    val_score, val_group = np.asarray(val_score, dtype=float), np.asarray(val_group)

    def alerts(f):
        t = segmented_thresholds(val_y, val_score, val_group, f, threshold_fn)
        return apply_segmented(val_score, val_group, t).sum() / n_days, t

    lo, hi = 1e-5, 0.5
    for _ in range(30):
        mid = float(np.sqrt(lo * hi))
        if alerts(mid)[0] > k:
            hi = mid
        else:
            lo = mid
    out = alerts(lo)[1]
    out["__fpr__"] = lo
    return out



def card_precision_by_day(y, score, day_ids, entity, k: int):
    """Card precision CP_k and normalised NCP_k per day (Dal Pozzolo et al., 2018, Eq. 5 and 6).

    The score of a card on a day is the highest score of its transactions. The k cards with the
    highest score are the alerts. A card is fraudulent on a day when one of its transactions
    that day is fraud. CP_k = detected fraudulent cards / k. NCP_k = CP_k / Gamma, where
    Gamma = 1 if the number of fraudulent cards g >= k, else g / k.
    Returns (days, cp, ncp). Both are NaN on days without a fraudulent card.
    On such a day CP_k is 0 for every classifier, so it cannot tell models apart, and NCP_k is
    0 / 0. The day is left out of both means, so CP_k and NCP_k average the same days. Whether
    a day has a fraudulent card depends on the labels only, never on the model, so the
    comparison between models is not biased by leaving these days out.
    """
    df = pd.DataFrame({"d": np.asarray(day_ids), "e": np.asarray(entity),
                       "s": np.asarray(score, dtype=float), "y": np.asarray(y)})
    cards = df.groupby(["d", "e"]).agg(s=("s", "max"), y=("y", "max")).reset_index()
    days, cp, ncp = [], [], []
    for d, day in cards.groupby("d"):
        g = int(day["y"].sum())
        c = day.nlargest(k, "s")["y"].sum() / k
        days.append(d)
        cp.append(c if g > 0 else np.nan)       # no fraudulent card: the day is not scored
        ncp.append(c / (1.0 if g >= k else g / k) if g > 0 else np.nan)
    return np.array(days), np.array(cp), np.array(ncp)
