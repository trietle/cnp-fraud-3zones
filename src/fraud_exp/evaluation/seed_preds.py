"""Load the saved validation and test scores of several training seeds."""

from __future__ import annotations

import numpy as np

from fraud_exp.experiments.layout import drive_root


def load_preds_by_seed(seeds, n_val: int, n_test: int, out_root=None, run_suffix=None):
    """Returns (preds_by_seed, common). preds_by_seed is {seed: {"val": {model: p}, "test": ...}}.

    A seed is used only when it has a validation and a test file for some model. Only the models
    that every used seed has are kept, and their names are returned in `common`.
    """
    root = drive_root(out_root, run_suffix)
    preds_by_seed = {}
    for sd in seeds:
        d = root / f"tier1_seed_{sd}" / "preds"
        if not d.exists():
            print(f"seed {sd}: no results, skipped")
            continue
        val_p = {f.name[:-len("_val.npy")]: np.load(f) for f in sorted(d.glob("*_val.npy"))}
        tst = {f.name[:-len("_test.npy")]: np.load(f) for f in sorted(d.glob("*_test.npy"))}
        names = sorted(set(val_p) & set(tst))
        if not names:
            print(f"seed {sd}: no model with both validation and test scores, skipped")
            continue
        for n in names:
            assert len(val_p[n]) == n_val and len(tst[n]) == n_test, \
                f"seed {sd} {n}: length mismatch"
        preds_by_seed[sd] = {"val": {n: val_p[n] for n in names},
                             "test": {n: tst[n] for n in names}}
    if not preds_by_seed:
        raise SystemExit("No results of any seed. Run run_seed.sh for at least one seed.")
    common = sorted(set.intersection(*[set(v["test"]) for v in preds_by_seed.values()]))
    for v in preds_by_seed.values():
        v["val"] = {n: v["val"][n] for n in common}
        v["test"] = {n: v["test"][n] for n in common}
    print("seeds used:", sorted(preds_by_seed), "| models:", common)
    if len(preds_by_seed) < 3:
        print("Warning: fewer than 3 seeds. The std is not reliable.")
    return preds_by_seed, common


def add_seed_args(ap, default_seeds=(95, 96, 97, 98, 99)):
    """Arguments shared by the scripts that pool several seeds."""
    ap.add_argument("--seeds", type=int, nargs="+", default=list(default_seeds))
    ap.add_argument("--out-root", default=None, help="OUT_ROOT of the layout (env OUT_ROOT)")
    ap.add_argument("--run-suffix", default=None, help="RUN_SUFFIX of the layout (env RUN_SUFFIX)")
    ap.add_argument("--n-boot", type=int, default=1000,
                    help="bootstrap draws, use 200 for a quick check")
    ap.add_argument("--boot-seed", type=int, default=0,
                    help="seed of the bootstrap, for the resampled days and the resampled seeds")
    return ap


def load_context(a) -> dict:
    """Validation and test frames, labels, day ids and the pooled scores of all seeds."""
    from fraud_exp.data.loading import TIME_COL, load_split_frame, resolve_data_root
    from fraud_exp.experiments.config import load_config
    from fraud_exp.experiments.layout import agg_dir

    d = load_config([])["data"]
    split_dir = resolve_data_root(d["data_root"]) / d["split_subdir"]
    train, val, test = (load_split_frame(split_dir, s) for s in ("train", "val", "test"))
    y_va, y_te = val["isFraud"].to_numpy(), test["isFraud"].to_numpy()
    preds_by_seed, common = load_preds_by_seed(a.seeds, len(val), len(test),
                                               a.out_root, a.run_suffix)
    return dict(train=train, val=val, test=test, y_va=y_va, y_te=y_te,
                day_va=(val[TIME_COL].to_numpy() // 86400).astype(int),
                day_te=(test[TIME_COL].to_numpy() // 86400).astype(int),
                preds_by_seed=preds_by_seed, common=common,
                agg=agg_dir(a.out_root, a.run_suffix))
