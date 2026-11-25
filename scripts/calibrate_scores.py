"""Calibration of the saved scores of one seed, and Platt scaling before the FPR threshold.

Part 1: ECE, Brier score and PR AUC before and after isotonic and Platt scaling. The calibrator is
fit on one half of validation and scored on the other half, then the halves swap.
Part 2: Platt scaling is fit on validation only, then the same recall at fixed FPR rule is applied
to the calibrated scores. Test is not used to fit the calibrator or to choose a threshold.
Writes CSV files to <OUT_ROOT>_<suffix>/tier1_seed_<seed>/metrics/.

Example: uv run python scripts/calibrate_scores.py --seed 95
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from fraud_exp.data.loading import load_split_frame, resolve_data_root
from fraud_exp.evaluation.calibration import crossfit_table, fit_cal
from fraud_exp.evaluation.metrics import expected_calibration_error as ece
from fraud_exp.evaluation.thresholds import threshold_at_fpr
from fraud_exp.experiments.config import load_config
from fraud_exp.experiments.layout import preds_path, seed_dir
from fraud_exp.zones import FPR_TARGETS, load_scores

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=95)
ap.add_argument("--out-root", default=None, help="OUT_ROOT of the layout (env OUT_ROOT)")
ap.add_argument("--run-suffix", default=None, help="RUN_SUFFIX of the layout (env RUN_SUFFIX)")
a = ap.parse_args()

d = load_config([])["data"]
split_dir = resolve_data_root(d["data_root"]) / d["split_subdir"]
val, test = load_split_frame(split_dir, "val"), load_split_frame(split_dir, "test")
y_va, y_te = val["isFraud"].to_numpy(), test["isFraud"].to_numpy()
d_out = seed_dir(a.seed, a.out_root, a.run_suffix)
out = d_out / "metrics"

models = [m for m in ["logreg_embed", "lightgbm", "xgboost", "catboost", "mlp", "resnet_attn"]
          if preds_path(d_out, m, "val").exists() and preds_path(d_out, m, "test").exists()]
if not models:
    raise SystemExit(f"No model with validation and test scores in {d_out / 'preds'}")
s_va = {m: load_scores(d_out, m, "val", len(val)).astype(float) for m in models}
s_te = {m: load_scores(d_out, m, "test", len(test)).astype(float) for m in models}

# 1. Cross fit calibration on validation
calib = crossfit_table(y_va, s_va)
calib.to_csv(out / "calibration_crossfit.csv")
print("Calibration on validation, cross fit over the two halves")
print(calib.round(4).to_string())


def recall_fpr(y_thr, p_thr, y_eval, p_eval):
    """Pick each threshold on (y_thr, p_thr), then measure recall and FPR on (y_eval, p_eval)."""
    rows = {}
    for t in FPR_TARGETS:
        hit = p_eval >= threshold_at_fpr(y_thr, p_thr, t)
        tp, fp = (hit & (y_eval == 1)).sum(), (hit & (y_eval == 0)).sum()
        fn, tn = (~hit & (y_eval == 1)).sum(), (~hit & (y_eval == 0)).sum()
        rows[t] = dict(recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1))
    return pd.DataFrame(rows).T


# 2. Platt scaling before the FPR threshold
platt, rows = {}, []
for n in models:
    pv, pt = s_va[n], s_te[n]
    cal = fit_cal("platt", y_va, pv)
    cv, ct = np.clip(cal(pv), 0, 1), np.clip(cal(pt), 0, 1)
    platt[n] = {"raw_val": pv, "raw_test": pt, "val": cv, "test": ct}
    raw, after = recall_fpr(y_va, pv, y_te, pt), recall_fpr(y_va, cv, y_te, ct)
    for tg in FPR_TARGETS:
        rows.append({"model": n, "target_fpr": tg,
                     "fpr_raw": raw.loc[tg, "fpr"], "fpr_platt": after.loc[tg, "fpr"],
                     "recall_raw": raw.loc[tg, "recall"], "recall_platt": after.loc[tg, "recall"]})
cmp = pd.DataFrame(rows)
cmp["x_target_raw"] = cmp["fpr_raw"] / cmp["target_fpr"]
cmp["x_target_platt"] = cmp["fpr_platt"] / cmp["target_fpr"]
cmp.to_csv(out / "platt_fpr_comparison.csv", index=False)
recall_platt = cmp.pivot(index="target_fpr", columns="model", values="recall_platt")
recall_platt.index = [f"{t:.1%}" for t in recall_platt.index]
recall_platt.to_csv(out / "recall_at_fpr_test_platt.csv")

print("\nActual FPR on test as a multiple of the target (1.0 is on target)")
mult = pd.concat({"raw": cmp.pivot(index="model", columns="target_fpr", values="x_target_raw"),
                  "platt": cmp.pivot(index="model", columns="target_fpr",
                                     values="x_target_platt")}, axis=1)
mult.columns = [f"{a_} {b:.1%}" for a_, b in mult.columns]
print(mult.round(2).to_string())

cal_test = pd.DataFrame({n: {"ece_raw": ece(y_te, v["raw_test"]), "ece_platt": ece(y_te, v["test"]),
                             "brier_raw": brier_score_loss(y_te, v["raw_test"]),
                             "brier_platt": brier_score_loss(y_te, v["test"])}
                         for n, v in platt.items()}).T
cal_test.to_csv(out / "platt_calibration_test.csv")
print("\nCalibration on test, before and after Platt")
print(cal_test.round(4).to_string())

# Conclusion written from the numbers
d_fpr = float((cmp["fpr_platt"] - cmp["fpr_raw"]).abs().max())
d_rec = float((cmp["recall_platt"] - cmp["recall_raw"]).abs().max())
print(f"\nLargest change of the FPR on test after Platt: {d_fpr:.6f} | "
      f"largest change of recall: {d_rec:.6f}")
extra_ties = {n: max(0, len(np.unique(v["raw_val"])) - len(np.unique(v["val"])))
              for n, v in platt.items()}
worst = max(extra_ties, key=extra_ties.get)
print(f"Extra tied validation scores made by Platt (most, by model): {extra_ties[worst]} ({worst})")
if d_fpr < 1e-9 and d_rec < 1e-9:
    print("Platt is a monotone map. The threshold chosen on validation keeps the same rows above "
          "it, so the decisions on test do not change.")
else:
    moved = cmp[(cmp["fpr_platt"] - cmp["fpr_raw"]).abs() > 1e-9]
    print("Platt changed some decisions. The ranking only changes through ties made by the "
          "logit clipping.")
    print(moved[["model", "target_fpr", "fpr_raw", "fpr_platt", "recall_raw",
                 "recall_platt"]].round(5).to_string(index=False))
w = cmp.loc[cmp["x_target_raw"].idxmax()]
print(f"Largest FPR miss with raw scores: {w['model']} at {w['target_fpr']:.1%} = "
      f"{w['x_target_raw']:.1f} times the target")
print(f"Fraud rate: validation {y_va.mean():.4f} | test {y_te.mean():.4f}")
print(f"Models with a lower test ECE after Platt: "
      f"{int((cal_test['ece_platt'] < cal_test['ece_raw']).sum())} of {len(cal_test)}")
print(f"Models with a lower test Brier after Platt: "
      f"{int((cal_test['brier_platt'] < cal_test['brier_raw']).sum())} of {len(cal_test)}")
print(f"\nFiles in {out}")
