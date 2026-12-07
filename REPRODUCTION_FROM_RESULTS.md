# Three zones analysis from the trained results (no training)

This file reproduces the three zones analysis and every pooled result from the trained T4 results on Google Drive. Nothing is trained. The scripts read the saved validation and test scores and choose every threshold on validation. A machine without a GPU is enough. Run every command from the repository root.

For the full pipeline with training, see `REPRODUCTION_COLAB.md` (as run for the paper) or `REPRODUCTION_LOCAL.md`.

| Step | Main command | Needs |
|---|---|---|
| 0. Setup | `uv sync --inexact` | Python 3.13 |
| 1. Download the trained results | `scripts/download_results.py` | about 9 GB free disk space during the download |
| 2. Data and temporal split | `scripts/download_ieee_cis.py`, `scripts/prepare_data.py` | a Kaggle token |
| 3. Three zones analysis | `scripts/aggregate_seeds.py`, `scripts/review_budget_seeds.py` and others | the outputs of steps 1 and 2 |
| 4. Comparison with the pooled files of Drive | a short Python check | the backup of step 3 |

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
| `fraud_baselines_from_github_tuned_t4/` | IEEE-CIS, 6 models, seeds 95 to 99 | 7.1 GB |
| `sparkov_from_github_tuned_t4/` | Sparkov, 6 models, seeds 95 to 99 | 1.9 GB |

Each folder holds `runs_log.csv`, `tier1_multiseed/` (the pooled files of the Colab run) and, for every seed, `tier1_seed_<seed>/preds/` (validation and test scores), `metrics/`, `logs/` and `plots/`, plus `mlflow.db` and `mlruns/`.

**Notes**

- The script downloads one zip per dataset from Google Drive with `gdown`, unzips it into the repository root and removes the zip.
- An existing results folder is kept and its download is skipped. `--force` renames the old folder to `<folder>.old-<time>` and puts the new one in its place. Nothing is deleted. `--keep-zip` keeps the zip.
- The script stops before it replaces anything when the zip has no `runs_log.csv`, no `tier1_multiseed/` or no `preds/` folder for one of the seeds.
- The analysis reads about 32 MB of the IEEE-CIS folder and 64 MB of the Sparkov folder. `mlruns/` and `mlflow.db` are the largest parts and are not needed for the analysis.
- The unzip gives every file the time of the unzip, not the time of the run. `scripts/stage_done.py --stage final` compares these times, so it can report finished models as unfinished in a downloaded folder. Steps 3 and 4 do not use file times.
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
- When the data is in another folder, set `FRAUD_DATA_ROOT=<folder that holds ieee-cis/ and sparkov/>` for every command of steps 2 and 3.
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

## Step 3: three zones analysis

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
  OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 \
    uv run python scripts/$s.py --seeds 95 96 97 98 99 --n-boot 10000
done
for s in rank_agreement card_precision fixed_warn_threshold segmented_warn \
         one_warn_per_card
do
  OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 \
    uv run python scripts/$s.py --seeds 95 96 97 98 99
done
```

Sparkov, with the supplementary K grid:

```
for s in aggregate_seeds review_budget_seeds eval_card_groups
do
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 \
    uv run python scripts/$s.py --seeds 95 96 97 98 99 --n-boot 10000
done
for s in card_precision fixed_warn_threshold segmented_warn one_warn_per_card
do
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 \
    uv run python scripts/$s.py --seeds 95 96 97 98 99
done
FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 \
  uv run python scripts/review_budget_seeds.py --seeds 95 96 97 98 99 --n-boot 10000 \
  --k-grid 4 6 13 39 65 129
```

**Output**

`<results folder>/tier1_multiseed/`, for example `review_budget.csv`, `review_budget_recall_ci.csv`, `review_workload_split.csv`, `rolling_windows_ci.csv`, `seed_bootstrap_table.csv`, `by_card_group.csv` and `by_card_group_ci.csv`. Step 7.6 of `REPRODUCTION_COLAB.md` lists every file and its columns.

**Notes**

- The results folder is `<OUT_ROOT>_<RUN_SUFFIX>`, so `OUT_ROOT=./fraud_baselines_from_github` and `RUN_SUFFIX=tuned_t4` point to the downloaded folder.
- The three zones of each test day: BLOCK is every score at or above `t_block`, chosen on validation at a target FPR of 0.1%. WARN is the K highest scores among the rest. ALLOW is all other transactions. K takes the values 30, 50, 100, 300, 500 and 1000. Policy A only reviews the top K, and policy B only blocks.
- Every threshold comes from validation. The test set gives only the reported numbers.
- The std over seeds measures training noise alone. Each CI is a two-level bootstrap: every draw resamples the test days (the same days for all seeds and models) and the seeds, and takes the mean over the resampled seeds. The CI is the 2.5th and 97.5th percentiles of this mean. `pairwise_significance.csv` marks a difference as significant when this CI excludes zero. The pooled CI files (`seed_bootstrap_table.csv`, `rolling_windows_ci.csv`, `review_budget_recall_ci.csv`, `by_card_group_ci.csv`) have no seed column. The default is `--n-boot 1000` with a fixed bootstrap seed, so a rerun gives the same numbers. The three scripts above use 10,000 draws. On a CPU, `aggregate_seeds.py` takes about 26 min on IEEE-CIS and 85 min on Sparkov.
- `rank_agreement` is IEEE-CIS only. The supplementary K grid of Sparkov keeps the ratio of K to the daily number of frauds equal to that of the main grid on IEEE-CIS.
- `review_budget_seeds.py --k-grid ...` ends with exit code 1 even when it succeeds. Check that `review_budget_extra_k.csv` and `review_budget_recall_ci_extra_k.csv` were written.
- Never change the scores and models in `tier1_seed_<seed>/` (`preds/`, `models/`). They are the trained results. Only `scripts/calibrate_scores.py` (Step 4) rewrites its own files in `tier1_seed_<seed>/metrics/`.

## Step 4: comparison with the pooled files of Drive

**Command**

```
uv run python - <<'EOF'
from pathlib import Path
import numpy as np, pandas as pd
for root in ["fraud_baselines_from_github_tuned_t4", "sparkov_from_github_tuned_t4"]:
    for old in sorted(Path(root, "tier1_multiseed_drive").glob("*.csv")):
        new = Path(root, "tier1_multiseed", old.name)
        a, b = pd.read_csv(old), pd.read_csv(new)
        num = a.select_dtypes("number").columns
        same = a.shape == b.shape and a.drop(columns=num).equals(b.drop(columns=num))
        diff = np.nanmax(np.abs(a[num].values - b[num].values)) if same and len(num) else None
        print(root, old.name, "same layout" if same else "LAYOUT DIFFERS", "max diff", diff)
EOF
```

**Notes**

- A maximum difference of 0 in every file means that the local analysis reproduces the pooled files of the Colab run. `None` means that the file has only text columns.
- The Colab run used 1,000 draws and a CI per seed. So the CI columns differ, and `rolling_windows_ci.csv`, `by_card_group.csv` and `pairwise_significance.csv` change layout. Every point estimate must still match.
- `scripts/threshold_null_band.py` simulates, from the validation days alone, how far the realised FPR / target FPR can move when the test data follows the validation data (day-block bootstrap of the threshold and of the evaluation days). It writes `threshold_null_band.csv` (one band per seed) and `threshold_null_band_pooled.csv` (the band and the one-sided p value of the mean ratio over seeds, from the same two-level bootstrap over validation days and seeds). With `--val-neg-target` and `--window-days` it keeps the last validation days up to a number of legitimate rows and uses consecutive test windows of a fixed length, so that two datasets can be compared at the same sampling error. The third command matches Sparkov to IEEE-CIS: 57203 is the number of legitimate validation rows of IEEE-CIS (column `n_neg_val`) and 5.266756365740741 is the length in days of one of its four test windows (column `window_days`). With 10,000 draws the three runs take about 17, 81 and 17 minutes on a CPU:

  ```bash
  OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000 \
      --val-neg-target 57203 --window-days 5.266756365740741 --tag _matched
  ```

  The same matching is repeated on the first and the middle 26 validation days of Sparkov (`--val-days FIRST N`, target 0.1% only), to check how much the matched band depends on the choice of validation days.

  ```bash
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000 \
      --targets 0.001 --val-days 0 26 --window-days 5.266756365740741 --tag _matched_early
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_null_band.py --n-boot 10000 \
      --targets 0.001 --val-days 27 26 --window-days 5.266756365740741 --tag _matched_mid
  ```
- `scripts/threshold_rules.py` compares the threshold rule of the window tables with three rules fixed in advance: Learn-then-Test on validation (binomial p-value, delta = 0.05), the same rule re-estimated every test day on a sliding window of up to 21 labelled days that ends 7 days before the test day (label delay, training days are not used, so the first test days have shorter windows), and Learn-then-Test on that sliding window. The window `gap` repeats every rule on the test days after a gap of 7 days (`--gap-days`). It writes `threshold_rules.csv` (realised FPR / target, recall and declines per day per window) and stops if its first rule does not reproduce `rolling_windows.csv`. Each run takes less than a minute on a CPU:

  ```bash
  OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_rules.py
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/threshold_rules.py
  ```
- `scripts/calibrate_scores.py` fits Platt scaling on validation and applies the same threshold rule to the calibrated scores. It writes `platt_fpr_comparison.csv`, `calibration_crossfit.csv`, `platt_calibration_test.csv` and `recall_at_fpr_test_platt.csv` to `tier1_seed_<seed>/metrics/`, one run per seed. The summary reads `platt_fpr_comparison.csv`:

  ```bash
  for s in 95 96 97 98 99
  do
    OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/calibrate_scores.py --seed $s
    FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/calibrate_scores.py --seed $s
  done
  ```
- `scripts/summarize_results.py` computes every reported number from these files and the data, and writes one table `results_summary.csv` (key, value, display format, source file). Add `--sparkov` to include the second dataset. It reads the outputs of every script above, so it runs after them. `scripts/block_per_day.py` must also run first:

  ```bash
  OUT_ROOT=./fraud_baselines_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/block_per_day.py
  FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 PYTHONPATH=src uv run python scripts/block_per_day.py
  PYTHONPATH=src uv run python scripts/summarize_results.py --results fraud_baselines_from_github_tuned_t4 \
      --sparkov sparkov_from_github_tuned_t4 --data-root datasets
  ```
- `scripts/plot_results.py` draws the pooled results as vector PDF figures (realised FPR / target per window with the reference band, recall gain over policy A against the budget ratio, with a panel for an expert who recognises a fraud in WARN with probability p, recall by card group). Each point is a mean over seeds of a column of the files above. It needs `results_summary.csv` and, for the Sparkov panels, the Sparkov folder:

  ```bash
  PYTHONPATH=src uv run python scripts/plot_results.py --results fraud_baselines_from_github_tuned_t4 \
      --sparkov sparkov_from_github_tuned_t4
  ```
