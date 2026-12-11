# Pooled results from the trained results (no training)

This file reproduces every pooled result, the summary table of all reported numbers and the figures from the trained T4 results on Google Drive. Nothing is trained. The scripts read the saved validation and test scores, choose static thresholds on validation, and replay rolling rules using labels available under the specified delay. A machine without a GPU is enough. Run every command from the repository root.

For the full pipeline with training, see `REPRODUCTION_COLAB.md` (as run for the reported results) or `REPRODUCTION_LOCAL.md`.

| Step | Main command | Needs |
|---|---|---|
| 0. Setup | `uv sync --inexact` | Python 3.13 |
| 1. Download the trained results | `scripts/download_results.py` | about 10 GB free disk space during the download |
| 2. Data and temporal split | `scripts/download_ieee_cis.py`, `scripts/prepare_data.py` | a Kaggle token |
| 3. Pooled analysis | `scripts/aggregate_seeds.py`, `scripts/review_budget_seeds.py` and others | the outputs of steps 1 and 2 |
| 4. Reference band of the realised FPR | `scripts/threshold_null_band.py` | steps 1 and 2 |
| 5. Threshold rules | `scripts/threshold_rules.py` | step 3 |
| 6. Platt scaling | `scripts/calibrate_scores.py` | steps 1 and 2 |
| 7. Summary table of the reported numbers | `scripts/summarize_results.py` | steps 3 to 6 |
| 8. Figures | `scripts/plot_results.py` | step 7 |
| 9. Comparison with the files of Drive | a short Python check | the backups of steps 3 and 6 |

After `uv sync`, the package is installed in the project environment. The analysis commands also set `PYTHONPATH=src` so they can use the local source in an environment without the package installed.

## Step 0: setup

**Command**

```
UV_PROJECT_ENVIRONMENT=<path of the active Python 3.13 environment> uv sync --inexact
```

**Notes**

- The versions of every package are pinned in `uv.lock`.
- `gdown`, which step 1 needs, is in the `dev` group of `pyproject.toml`. `uv sync` installs it.

## Step 1: download the trained results

**Command**

```
uv run python scripts/download_results.py
uv run python scripts/download_results.py --only sparkov   # one dataset only
```

**Output**

| Folder | Content | Size |
|---|---|---|
| `fraud_baselines_from_github_tuned_t4/` | IEEE-CIS, 6 models, seeds 95 to 99 | 7.5 GB |
| `sparkov_from_github_tuned_t4/` | Sparkov, 6 models, seeds 95 to 99 | 1.9 GB |

Each folder holds `runs_log.csv`, `tier1_multiseed/` (the pooled files of the Colab run) and, for every seed, `tier1_seed_<seed>/preds/` (validation and test scores), `metrics/`, `logs/` and `plots/`, plus `mlflow.db` and `mlruns/`.

**Notes**

- The script downloads one zip per dataset from Google Drive with `gdown`, unzips it into the repository root and removes the zip.
- An existing results folder is kept and its download is skipped. `--force` renames the old folder to `<folder>.old-<time>` and puts the new one in its place. Nothing is deleted. `--keep-zip` keeps the zip.
- The script stops before it replaces anything when the zip has no `runs_log.csv`, no `tier1_multiseed/` or no `preds/` folder for one of the seeds.
- The analysis reads about 32 MB of the IEEE-CIS folder and 64 MB of the Sparkov folder. `mlruns/` and `mlflow.db` are the largest parts and are not needed for the analysis.
- The unzip gives every file the time of the unzip, not the time of the run. `scripts/stage_done.py --stage final` compares these times, so it can report finished models as unfinished in a downloaded folder. Steps 3 to 9 do not use file times.
- `runs_log.csv` records one row per seed: the dataset id, the GPU (Tesla T4), the versions of Python, torch and CUDA, and the test PR AUC of each model.

## Step 2: data and temporal split

The scores carry no labels and no dates. The analysis takes both from the same temporal split that the training used.

**Command**

```
uv run python scripts/download_ieee_cis.py
uv run python scripts/download_sparkov.py
uv run python scripts/convert_sparkov.py
uv run python scripts/prepare_data.py
FRAUD_DATASET=sparkov uv run python scripts/prepare_data.py
```

**Output**

`datasets/<dataset>/processed/` holds `train.parquet`, `val.parquet`, `test.parquet` and `fingerprint.json`.

**Notes**

- A Kaggle token is needed at `~/.kaggle/access_token` or `~/.kaggle/kaggle.json`. The competition rules of IEEE-CIS must be accepted on kaggle.com. See Step 1 of `REPRODUCTION_COLAB.md`.
- The split is chronological: 80% train, 10% validation, 10% test, with no gap.
- `prepare_data.py` also builds the preprocessing cache for training. The analysis does not read the cache.
- When the data is in another folder, set `FRAUD_DATA_ROOT` to the folder that holds `ieee-cis/` and `sparkov/` for Steps 2 to 6. Pass that same folder to `--data-root` in Step 7.
- The split must be the one of the training. Its id in `fingerprint.json` must equal the `dataset_id` column of `runs_log.csv`: `cb4e4ec32913` for IEEE-CIS and `e46b8d439dff` for Sparkov. Check it with:

```
uv run python - <<'EOF'
import json, pandas as pd
from fraud_exp.data.loading import resolve_data_root
for ds, res in [("ieee-cis", "fraud_baselines_from_github_tuned_t4"),
                ("sparkov", "sparkov_from_github_tuned_t4")]:
    fp = json.load(open(resolve_data_root(None) / ds / "processed" / "fingerprint.json"))["id"]
    runs = set(pd.read_csv(f"{res}/runs_log.csv")["dataset_id"])
    print(ds, "split", fp, "runs", runs, "OK" if runs == {fp} else "MISMATCH")
EOF
```

- The size, time span and fraud rate of each set can be recomputed from the parquet files, without `fingerprint.json`. The span in days is the time between the first and the last transaction of the set, not the number of calendar days:

```
uv run python - <<'EOF'
import json, pandas as pd
from fraud_exp.data.loading import resolve_data_root
root = resolve_data_root(None)
for ds in ["ieee-cis", "sparkov"]:
    fp = json.load(open(root / ds / "processed" / "fingerprint.json"))["splits"]
    for split in ["train", "val", "test"]:
        df = pd.read_parquet(root / ds / "processed" / f"{split}.parquet", columns=["TransactionDT", "isFraud"])
        t, f = df.TransactionDT, fp[split]
        pq = (len(df), round(float(t.max() - t.min()) / 86400, 1), round(100 * float(df.isFraud.mean()), 2))
        fj = (f["rows"], round((f["t_max"] - f["t_min"]) / 86400, 1), round(100 * f["fraud_rate"], 2))
        print(ds, split, "rows, days, fraud %", pq, "OK" if pq == fj else f"DIFF fingerprint {fj}")
EOF
```

## Step 3: pooled analysis

**Command**

Keep a backup of the pooled files of Drive first, because the analysis overwrites `tier1_multiseed/`:

```
cp -r fraud_baselines_from_github_tuned_t4/tier1_multiseed fraud_baselines_from_github_tuned_t4/tier1_multiseed_drive
cp -r sparkov_from_github_tuned_t4/tier1_multiseed sparkov_from_github_tuned_t4/tier1_multiseed_drive
```

IEEE-CIS:

```
for s in aggregate_seeds review_budget_seeds eval_card_groups
do
  OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src \
    uv run python scripts/$s.py --seeds 95 96 97 98 99 --n-boot 10000
done
for s in rank_agreement card_precision fixed_warn_threshold segmented_warn \
         one_warn_per_card block_per_day
do
  OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src \
    uv run python scripts/$s.py --seeds 95 96 97 98 99
done
```

Sparkov, with the supplementary K grid:

```
for s in aggregate_seeds review_budget_seeds eval_card_groups
do
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src \
    uv run python scripts/$s.py --seeds 95 96 97 98 99 --n-boot 10000
done
for s in card_precision fixed_warn_threshold segmented_warn one_warn_per_card block_per_day
do
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src \
    uv run python scripts/$s.py --seeds 95 96 97 98 99
done
FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src \
  uv run python scripts/review_budget_seeds.py --seeds 95 96 97 98 99 --n-boot 10000 \
  --k-grid 4 6 13 39 65 129
```

**Output**

`<results folder>/tier1_multiseed/`, for example `seed_bootstrap_table.csv`, `pairwise_significance.csv`, `rolling_windows.csv`, `rolling_windows_ci.csv`, `review_budget.csv`, `review_budget_recall_ci.csv`, `review_workload_split.csv`, `by_card_group.csv`, `by_card_group_ci.csv`, `block_per_day.csv` and `block_per_day_summary.csv`. Step 7.6 of `REPRODUCTION_COLAB.md` lists the main files and their columns.

**Notes**

- The results folder is `<OUT_ROOT>_<RUN_SUFFIX>`, so `OUT_ROOT=./fraud_baselines_from_github` and `RUN_SUFFIX=tuned_t4` point to the downloaded folder.
- The three zones of each test day: BLOCK is every score at or above `t_block`, chosen on validation at a target FPR of 0.1%. WARN is the K highest scores among the rest. ALLOW is all other transactions. K takes the values 30, 50, 100, 300, 500 and 1000. Policy A only reviews the top K, and policy B only blocks.
- The static thresholds in this step come from validation. Step 5 also evaluates rolling rules with delayed labels.
- The std over seeds measures training noise alone. Each CI is a two-level bootstrap: every draw resamples the test days (the same days for all seeds and models) and the seeds, and takes the mean over the resampled seeds. The CI is the 2.5th and 97.5th percentiles of this mean. `pairwise_significance.csv` marks a difference as significant when this CI excludes zero. The pooled CI files (`seed_bootstrap_table.csv`, `rolling_windows_ci.csv`, `review_budget_recall_ci.csv`, `by_card_group_ci.csv`) have no seed column. The default is `--n-boot 1000` with a fixed bootstrap seed, so a rerun gives the same numbers. The three scripts of the first loop use 10,000 draws.
- On a CPU, `aggregate_seeds.py` takes about 28 min on IEEE-CIS and 85 min on Sparkov.
- `rank_agreement` is IEEE-CIS only. The supplementary K grid of Sparkov keeps the ratio of K to the daily number of frauds equal to that of the main grid on IEEE-CIS.
- `review_budget_seeds.py --k-grid ...` ends with exit code 1 even when it succeeds. Check that `review_budget_extra_k.csv` and `review_budget_recall_ci_extra_k.csv` were written.
- `block_per_day.py` reports the daily number of BLOCK decisions over the full test days. The first test day also holds validation transactions, so it is kept in `block_per_day.csv` with `full_day = False` and left out of `block_per_day_summary.csv`.
- Never change the scores and models in `tier1_seed_<seed>/` (`preds/`, `models/`). They are the trained results. Only `scripts/calibrate_scores.py` (Step 6) rewrites its own files in `tier1_seed_<seed>/metrics/`.

## Step 4: reference band of the realised FPR

**Command**

```bash
OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000
FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000
FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000 \
    --val-neg-target 57203 --window-days 5.266756365740741 --tag _matched
FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000 \
    --targets 0.001 --val-days 0 26 --window-days 5.266756365740741 --tag _matched_early
FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000 \
    --targets 0.001 --val-days 27 26 --window-days 5.266756365740741 --tag _matched_mid
```

**Output**

`threshold_null_band<tag>.csv` (one band per seed) and `threshold_null_band<tag>_pooled.csv` (the band and the one-sided p value of the mean ratio over seeds) in `tier1_multiseed/`.

**Notes**

- The script simulates, from the validation days alone, how far the realised FPR / target FPR can move when the test data follows the validation data (day-block bootstrap of the threshold and of the evaluation days). The pooled band comes from the same two-level bootstrap over validation days and seeds.
- `--val-neg-target` keeps enough recent validation days to reach the specified number of legitimate rows. `--window-days` sets the length of each consecutive test window. The third command uses the IEEE-CIS validation count of 57,203 and window length of 5.266756365740741 days as targets for Sparkov. The pooled `all` row still spans about 47.4 days on matched Sparkov and 21.1 days on IEEE-CIS.
- The last two commands repeat the matching on the first and the middle 26 validation days of Sparkov (`--val-days FIRST N`, target 0.1% only), to check how much the matched band depends on the choice of validation days.
- With 10,000 draws the first three runs take about 17, 81 and 17 minutes on a CPU. Each run uses one core, so the runs can go in parallel.

## Step 5: threshold rules

**Command**

```bash
OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_rules.py
FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_rules.py
```

**Output**

`threshold_rules.csv` in `tier1_multiseed/`: realised FPR / target, recall and declines per day, per rule, seed, model and window.

**Notes**

- The script compares the threshold rule of the window tables with three rules fixed in advance: Learn-then-Test on validation (binomial p value, delta = 0.05), the same rule re-estimated every test day on a sliding window of up to 21 labelled days that ends 7 days before the test day (label delay, training days are not used, so the first test days have shorter windows), and Learn-then-Test on that sliding window.
- The window `gap` repeats every rule on the test days after a gap of 7 days (`--gap-days`).
- The script stops if its first rule does not reproduce `rolling_windows.csv` of Step 3.
- Each run takes less than a minute on a CPU.

## Step 6: Platt scaling

**Command**

The script rewrites four files in `tier1_seed_<seed>/metrics/`. Keep a backup of them first:

```bash
for d in fraud_baselines_from_github_tuned_t4 sparkov_from_github_tuned_t4; do for s in 95 96 97 98 99; do
  mkdir -p $d/metrics_drive/tier1_seed_$s
  cp $d/tier1_seed_$s/metrics/{platt_fpr_comparison,calibration_crossfit,platt_calibration_test,recall_at_fpr_test_platt}.csv $d/metrics_drive/tier1_seed_$s/
done; done
```

Then run one seed at a time:

```bash
for s in 95 96 97 98 99
do
  OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/calibrate_scores.py --seed $s
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/calibrate_scores.py --seed $s
done
```

**Output**

`platt_fpr_comparison.csv`, `calibration_crossfit.csv`, `platt_calibration_test.csv` and `recall_at_fpr_test_platt.csv` in `tier1_seed_<seed>/metrics/`. The summary of Step 7 reads `platt_fpr_comparison.csv`.

**Notes**

- The script fits Platt scaling on validation and applies the same threshold rule to the calibrated scores.
- The Platt files on Drive were rewritten with this script on 2026-12-11. A rerun gives the same four files byte for byte. The Colab run had written them with an earlier version of the code, before the threshold rule kept every ROC point and before the Platt logit dropped its clip at 1e-6. Only these files were replaced in the zips. Every other file stays as the Colab run wrote it.

## Step 7: summary table of the reported numbers

**Command**

```bash
PYTHONPATH=src uv run python scripts/summarize_results.py --results fraud_baselines_from_github_tuned_t4 \
    --sparkov sparkov_from_github_tuned_t4 --data-root datasets
```

**Output**

`fraud_baselines_from_github_tuned_t4/tier1_multiseed/results_summary.csv`: one row per reported number, with its key, value, display format and source file.

**Notes**

- The script reads the outputs of Steps 3 to 6 and the split of Step 2, so it runs after them. It stops if the runs did not use the split of `fingerprint.json`.
- Without `--sparkov` the table holds the IEEE-CIS numbers only.
- `--data-root` is the folder that holds `ieee-cis/` and `sparkov/` (default `datasets` in the repository root). The script does not read `FRAUD_DATA_ROOT`.

## Step 8: figures

**Command**

```bash
PYTHONPATH=src uv run python scripts/plot_results.py --results fraud_baselines_from_github_tuned_t4 \
    --sparkov sparkov_from_github_tuned_t4
```

**Output**

Vector PDF figures in `fraud_baselines_from_github_tuned_t4/tier1_multiseed/figures/` (`--out` sets another folder):

| File | Content | Sources |
|---|---|---|
| `fpr_windows_both.pdf` | realised FPR / target per test window with the reference band, IEEE-CIS and Sparkov, targets 0.1% and 1% | `rolling_windows.csv`, `rolling_windows_ci.csv`, `threshold_null_band_pooled.csv` |
| `gain_vs_ratio.pdf` | recall gain of the three zones over policy A against the budget ratio, with a panel for an expert who recognises a fraud in WARN with probability p | `review_budget.csv`, `review_budget_recall_ci.csv`, Sparkov `*_extra_k.csv` |
| `card_groups.pdf` | recall at FPR 1% of each card group | `by_card_group.csv`, `by_card_group_ci.csv` |

**Notes**

- Each point is a mean over seeds of a column of the files above.
- The figures store no creation date, so a rerun on unchanged inputs gives the same files byte for byte.

## Step 9: comparison with the files of Drive

**Command**

```
uv run python - <<'EOF'
from pathlib import Path
import numpy as np, pandas as pd
CI = ("ci_", "_lo", "_hi", "_low", "_high", "n_excl_zero", "n_boot", "significant")
for root in ["fraud_baselines_from_github_tuned_t4", "sparkov_from_github_tuned_t4"]:
    for old in sorted(Path(root, "tier1_multiseed_drive").glob("*.csv")):
        if "formatted" in old.name:
            continue
        a, b = pd.read_csv(old), pd.read_csv(Path(root, "tier1_multiseed", old.name))
        cols = [c for c in a.columns if c in b.columns and not any(t in c for t in CI)]
        keys = [c for c in cols if a[c].dtype == object or c in ("seed", "k", "target_fpr")]
        vals = [c for c in cols if c not in keys]
        m = a[cols].merge(b[cols], on=keys, suffixes=("_drive", "_new"))
        diff = max((np.nanmax(np.abs(m[c + "_drive"].astype(float) - m[c + "_new"].astype(float)))
                    for c in vals), default=None) if len(m) else None
        print(root, old.name, "rows", len(a), "matched", len(m), "max diff", diff)
EOF
```

**Notes**

- The check compares the point estimates only: the columns that both files share, without the CI bounds. Every file must match all its rows with a maximum difference of 0 (about 1e-16 from rounding in `pairwise_significance.csv`). `None` marks a file with CI columns only (`review_budget_recall_ci*.csv`).
- The CIs differ, because the Colab run used 1,000 draws and one CI per seed, and the local run uses 10,000 draws of the two-level bootstrap.
- The layout of several files changed after the Colab run:

| File | Change |
|---|---|
| `bootstrap_per_seed.csv` | the CI columns per seed are removed |
| `by_card_group.csv` | the CI columns are removed. The CIs are in `by_card_group_ci.csv` |
| `pairwise_significance.csv` | `n_excl_zero` is removed |
| `rolling_windows_ci.csv` | one CI per seed (480 rows) becomes one pooled CI (96 rows) |
| `review_budget.csv`, Sparkov `review_budget_extra_k.csv` | new columns `n_days`, `precision_cum` and `missed_amount_policy_a` |
| `review_budget_recall_ci*.csv` (both datasets) | four new columns, the CIs at an expert accuracy p = 0.7 |
| `seed_bootstrap_table*.csv` | same layout, other CI bounds |

- To compare the Platt files of Step 6, replace `tier1_multiseed_drive` by `metrics_drive/tier1_seed_<seed>` and `tier1_multiseed` by `tier1_seed_<seed>/metrics`. The difference must be 0 in every file.
