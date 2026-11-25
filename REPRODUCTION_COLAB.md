# Reproduction on Google Colab and Google Drive

This file gives the pipeline of the paper as it was run: data preparation on a local machine, HPO and final seeds on a Colab T4, results on Google Drive. Run every command from the repository root. Each step needs the output of the step before it. For a run on a local machine or a cloud VM without Colab and Drive, see `REPRODUCTION_LOCAL.md`.

The two datasets are IEEE-CIS (main) and Sparkov (negative control). The six models are `logreg_embed`, `lightgbm`, `xgboost`, `catboost`, `mlp` and `resnet_attn`. The final seeds are 95, 96, 97, 98 and 99.

| Step | Where | Main command |
|---|---|---|
| 0. Setup | local machine | `uv sync --inexact` |
| 1. Download | local machine | `scripts/download_ieee_cis.py`, `scripts/download_sparkov.py` |
| 2. Split and preprocessing cache | local machine, then copy to Drive | `scripts/prepare_data.py` |
| Colab CLI and GitHub | local machine | `uv tool install google-colab-cli` |
| 3. Hyperparameter optimisation | Colab T4 | `scripts/colab_hpo.sh` |
| 4. Final seeds | Colab T4 | `scripts/colab_run.sh` |
| 5. Pooling and three zones analysis | Colab T4 or local machine | `scripts/aggregate_seeds.py` and others |
| 6. Logging | Colab and local machine | written by the scripts |
| 7. Manual analysis of the results | local machine | Step 5 commands on a local copy |

## Step 0: setup

**Command**

```
UV_PROJECT_ENVIRONMENT=<path of the active Python 3.13 environment> uv sync --inexact
UV_PROJECT_ENVIRONMENT=<path of the active Python 3.13 environment> uv run ruff check .
```

**Notes**

- The project needs Python 3.13. The versions of every package are pinned in `uv.lock`.
- Without `UV_PROJECT_ENVIRONMENT`, uv creates its own `.venv` folder in the repository.
- `--inexact` keeps packages that are already in the environment.

## Step 1: download the data

**Command**

```
uv run python scripts/download_ieee_cis.py
uv run python scripts/download_sparkov.py
uv run python scripts/convert_sparkov.py
```

**Output**

- `datasets/ieee-cis/` holds the raw IEEE-CIS files, for example `train_transaction.csv` and `train_identity.csv`.
- `datasets/sparkov/` holds `fraudTrain.csv` and `fraudTest.csv`. `convert_sparkov.py` writes `train_transaction.csv` and `train_identity.csv` in the IEEE-CIS raw format to the same folder.

**Notes**

- A Kaggle token is needed at `~/.kaggle/access_token` or `~/.kaggle/kaggle.json`. The competition rules of IEEE-CIS must be accepted on kaggle.com.
- The default Sparkov slug is `kartik2112/fraud-detection`.
- `convert_sparkov.py` maps the Sparkov columns to the five names the pipeline needs (`TransactionID`, `isFraud`, `TransactionDT`, `TransactionAmt`, `card1`) plus the uid parts. The pipeline then runs unchanged on both datasets. The column mapping is in the docstring of the script.
- `datasets/` is ignored by git.

## Step 2: temporal split and preprocessing cache

**Command**

```
uv run python scripts/prepare_data.py
FRAUD_DATASET=sparkov uv run python scripts/prepare_data.py
uv run python scripts/check_cache.py
FRAUD_DATASET=sparkov uv run python scripts/check_cache.py
```

**Output**

- `datasets/<dataset>/processed/` holds `train`, `val` and `test` as parquet files and `fingerprint.json` (the dataset id).
- `datasets/<dataset>/processed/prep/<encoding>-<numeric_transform>/` holds the preprocessed arrays of train, validation and test for the six models. `meta.json` keeps the shape and the sha256 of each array.

**Notes**

- The split is chronological: 80% train, 10% validation, 10% test. An existing split is kept unless `--force` is given.
- The preprocessor is fitted on train only. The test array holds features only. Test labels are read only after the test gate opens in Step 4.
- `check_cache.py` only reads. It checks the rows, the row ids, the columns and the hashes of every split. The Colab notebooks run it again before any training.
- After this step, copy the folder `datasets/<dataset>/processed/` to `MyDrive/fraud_baselines_colab/datasets/<dataset>/processed/` on Google Drive. Delete the old `prep` folder on Drive first, because an upload does not remove old files. A stale cache stops the run with a hash error.

## Colab CLI and GitHub (needed for Steps 3 and 4)

Steps 3 and 4 run on Colab from the terminal of the local machine with the Colab CLI (`google-colab-cli`, https://github.com/googlecolab/google-colab-cli). The launchers `scripts/colab_hpo.sh` and `scripts/colab_run.sh` create the session, mount Drive, run the notebook, save the log and stop the session.

**Install**

```
uv tool install google-colab-cli
colab version
colab readme
```

**First login and check**

```
colab new -s test --gpu T4
colab status -s test
colab stop -s test
colab usage
```

**Minimum requirements**

| Item | Requirement |
|---|---|
| Local machine | Linux or macOS shell with `bash`, `python3` and `uv`. The launchers use `mktemp` and `sed -i`. |
| Google account | Access to Colab and to a T4 GPU. `colab usage` shows the compute units. `HIGH_MEM=1` needs Colab Pro or Pro+. |
| Google Drive | Free space for the data and the results. Measured sizes: `ieee-cis/processed` 2.2 GB, `sparkov/processed` 0.4 GB, IEEE-CIS results of 5 seeds 7.1 GB, Sparkov results of 5 seeds 1.9 GB, plus the HPO folders. |
| Session time | One IEEE-CIS seed took 32 to 57 minutes on a T4 (`runs_log.csv`). One Sparkov seed took 25 to 34 minutes. `TIMEOUT` (default 86400 s) must cover the whole run, because `colab exec` stops after 30 s without it. |
| GitHub | The branch `colab-running` of `trietle/cnp-fraud-3zones` holds the code that the notebooks clone. |

**Notes on the CLI**

- The first command that talks to Colab asks for a Google login. Follow the prompt of the CLI. The default authentication is `oauth2` (see `colab --help`).
- `KEEP=1` keeps the session after the run, for example to read files with `colab ls`. Stop it later with `colab stop -s <name>`. `colab sessions` lists the running sessions.
- The session log is saved to `fraud_baselines_out_colab_logs/` on the local machine.

**Notes on GitHub**

- Every run clones the newest commit of `BRANCH` (default `colab-running`). Push the code to this branch before a run. A change that is only on the local machine is not used by Colab.
- Private repository: a token is needed. Use a fine-grained token with read-only access to the contents of this repository only. Pass it as `GITHUB_TOKEN=<token>` on the command, or store it as the Colab secret `GITHUB_TOKEN` when the notebook runs in the browser. The launchers remove the token from the saved log and from the CLI history. The token is visible in the process list of the local machine while `colab exec` runs.
- Public repository: GitHub needs no token to clone. The current launchers and notebooks still expect `GITHUB_TOKEN`. `colab_run.sh` and `colab_hpo.sh` stop when the variable is not set, and the notebook asks for it with a prompt that blocks a run through the CLI. A run without a token needs a small code change in the launchers and in the clone cell. This change is not made yet.

## Step 3: hyperparameter optimisation on a Colab T4

**Command**

```
GITHUB_TOKEN=<read-only token> bash scripts/colab_hpo.sh ieee-cis smoke
GITHUB_TOKEN=<read-only token> bash scripts/colab_hpo.sh ieee-cis
GITHUB_TOKEN=<read-only token> bash scripts/colab_hpo.sh sparkov
```

The launcher runs `notebooks/colab_hpo.ipynb` or `notebooks/colab_hpo_sparkov.ipynb`. For each model the notebook calls:

```
uv run python scripts/run_hpo.py model=<model> seed=95 experiment=zones
```

**Output**

- `<OUT_ROOT>_hpo_t4/tier1_seed_95/hpo/` on Drive holds, for each model, the Optuna database, `<study>_trials.csv`, `<study>_summary.json`, `<study>_rerank.json` and `<study>_tuned.yaml`.

**Notes**

- The search spaces are in `configs/hpo/<model>.yaml`. The sampler is TPE with seed 95. The pruner is a median pruner. The budget is 50 finished trials per model. The objective is PR AUC on validation. The test set is never read.
- Re-ranking: the 5 best complete trials are trained again on seeds 1, 2 and 3. The trial with the best mean validation PR AUC is kept. These seeds are not used for the final seeds.
- `smoke` runs 2 trials per model and no re-ranking. It measures the time per trial.
- A repeated command resumes the same study and runs only the missing trials. Use `MODELS="a b"` to split the study over several sessions with the same `RUN_SUFFIX`.
- CatBoost on the GPU cannot be pruned, so each of its trials runs to its early stopping point.
- Store the chosen values in the repository:
  - IEEE-CIS: `configs/model/<model>.yaml`. The header names the study and the chosen trial.
  - Sparkov: `configs/tuned/sparkov/<model>.yaml`, taken from `<study>_tuned.yaml`. These files are added on top of `configs/model/` when `FRAUD_DATASET=sparkov`.
- Commit and push the configs to the branch `colab-running` before Step 4. The notebooks clone this branch from `trietle/cnp-fraud-3zones`.

## Step 4: final seeds on a Colab T4

**Command**

One seed per session. Repeat for the seeds 95 to 99, then for Sparkov.

```
SEEDS="95" GITHUB_TOKEN=<read-only token> bash scripts/colab_run.sh ieee-cis
SEEDS="95" GITHUB_TOKEN=<read-only token> bash scripts/colab_run.sh sparkov
```

For each model the notebook runs the dev stage, the final stage and the zone analysis. After the six models it runs the calibration check.

```
uv run python scripts/run_baseline.py model=<model> seed=<seed> experiment=zones
uv run python scripts/run_baseline.py model=<model> seed=<seed> experiment=zones stage=final final_eval=true
uv run python scripts/analyze_zones.py --model <model> --seed <seed>
uv run python scripts/calibrate_scores.py --seed <seed>
```

**Output**

`<OUT_ROOT>_tuned_t4/tier1_seed_<seed>/` on Drive, with:

- `models/`: one model file per model and the checkpoints of the networks
- `preds/`: `<model>_val.npy` and `<model>_test.npy`
- `metrics/`: `<model>.json`, `<model>_frozen.json`, `<model>_test.json`, `zones.csv`, `recall_at_fpr.csv`, `calibration_crossfit.csv`, `platt_*.csv`
- `logs/`: `run.log` and `test_access.log`

**Notes**

- The dev stage fits on train, uses early stopping on validation and freezes a max F1 threshold on validation. It never reads the test set.
- The final stage loads the frozen model and threshold and scores the test set once. The frozen file stores the config hash, so the final stage stops when the config changed after the dev stage.
- `scripts/stage_done.py` skips finished stages. After a disconnect, run the same command again and the run continues at the first unfinished stage. `FORCE=1` trains again.
- All seeds of one dataset must use the same `RUN_SUFFIX` (`tuned_t4`) and the same GPU type, because the pooling reads one results folder.
- The notebook stops when the GPU name does not contain `T4` (`REQUIRE_GPU`).
- The T4 runs are the basis of all paper numbers. Runs on a local machine are for tests only.

## Step 5: pooling and three zones analysis

**Command**

IEEE-CIS:

```
for s in aggregate_seeds review_budget_seeds eval_card_groups rank_agreement \
         card_precision fixed_warn_threshold segmented_warn one_warn_per_card
do
  OUT_ROOT=<drive>/fraud_baselines_from_github RUN_SUFFIX=tuned_t4 \
    uv run python scripts/$s.py --seeds 95 96 97 98 99
done
```

Sparkov:

```
for s in aggregate_seeds review_budget_seeds eval_card_groups card_precision \
         fixed_warn_threshold segmented_warn one_warn_per_card
do
  FRAUD_DATASET=sparkov OUT_ROOT=<drive>/sparkov_from_github RUN_SUFFIX=tuned_t4 \
    uv run python scripts/$s.py --seeds 95 96 97 98 99
done
FRAUD_DATASET=sparkov OUT_ROOT=<drive>/sparkov_from_github RUN_SUFFIX=tuned_t4 \
  uv run python scripts/review_budget_seeds.py --seeds 95 96 97 98 99 --k-grid 4 6 13 39 65 129
```

**Output**

`<OUT_ROOT>_tuned_t4/tier1_multiseed/`, for example `seed_bootstrap_table.csv`, `rolling_windows_ci.csv`, `review_budget.csv`, `review_budget_recall_ci.csv`, `by_card_group.csv` and `segmented_warn.csv`.

**Notes**

- The pooling cell of the run notebook does the same when every seed of `POOL_SEEDS` is done.
- The pooling scripts train nothing. They read the saved scores and choose every threshold on validation.
- Zones: BLOCK is score at or above `t_block`, chosen on validation at a target FPR. WARN is the K highest scores per day among the rest. ALLOW is all other rows. The budget K takes the values 30, 50, 100, 300, 500 and 1000.
- The std over seeds measures training noise. Each CI is a two-level bootstrap: every draw resamples the test days and the seeds. The default is `--n-boot 1000`. The reported CIs use `--n-boot 10000` (Step 7.4). Use `--n-boot 200` only for a quick check.
- `rank_agreement` is IEEE-CIS only. The extra K grid 4 to 129 keeps the ratio of K to the daily number of frauds equal to that of IEEE-CIS.
- A post hoc recompute on a local machine is allowed. It reads the T4 scores only and trains nothing. Keep a backup of the old pooled files first, for example `tier1_multiseed_v1/`.

## Step 6: logging

| Log | Location | Content |
|---|---|---|
| Run log of a seed | `tier1_seed_<seed>/logs/run.log` | everything printed during the run |
| Test access | `tier1_seed_<seed>/logs/test_access.log` | one line per opening of the test gate |
| Session table | `<results>/runs_log.csv` | one row per seed: start, end, minutes, dataset id, GPU, driver, Python, torch, CUDA, test PR AUC |
| MLflow | `<results>/mlflow.db`, `<results>/mlruns/` | parameters and metrics of every run |
| Optuna | `tier1_seed_95/hpo/` of the HPO folder | studies, trial tables, summaries, re-ranking |
| Colab sessions | `fraud_baselines_out_colab_logs/` on the local machine | session log saved by `colab_run.sh` and `colab_hpo.sh` |

**Notes**

- `<results>` is `<OUT_ROOT>_<RUN_SUFFIX>`.
- `colab_run.sh` removes the GitHub token from the saved session log and from the CLI history.
- Two sessions that write to the same Drive folder at the same time can lose MLflow rows. The result files are not affected.

## Step 7: manual analysis of the results on the local machine

The Colab sessions leave all results on Drive. The analysis below runs by hand on the local machine. It trains nothing and reads only the saved T4 scores. Run it after the last seed of a dataset is done.

### 7.1 Download the results from Drive

1. Open `MyDrive/fraud_baselines_colab/` on drive.google.com in the browser.
2. Download `fraud_baselines_from_github_tuned_t4/` and `sparkov_from_github_tuned_t4/`.
3. Unzip both into the repository root. Keep the folder names, because the scripts derive every path from `<OUT_ROOT>_<RUN_SUFFIX>`.

**Notes**

- Drive splits a large folder into several zip files. Unzip all parts into the same folder.
- The analysis needs `tier1_seed_<seed>/preds/`, `metrics/` and `logs/`, plus `runs_log.csv` and `tier1_multiseed/`. `models/` and `mlruns/` are the largest parts (about 7 GB for IEEE-CIS) and are not needed. They can be skipped to save time and disk space.
- `.gitignore` lists `fraud_baselines_*/` and `sparkov_from_*/`, so the two results folders are never committed.

### 7.2 Check that the download is complete

```
for s in 95 96 97 98 99
do
  for m in logreg_embed lightgbm xgboost catboost mlp resnet_attn
  do
    uv run python scripts/stage_done.py --stage final --model $m --seed $s \
      --out-root ./fraud_baselines_from_github --run-suffix tuned_t4 || echo "MISSING ieee-cis $m $s"
    FRAUD_DATASET=sparkov uv run python scripts/stage_done.py --stage final --model $m --seed $s \
      --out-root ./sparkov_from_github --run-suffix tuned_t4 || echo "MISSING sparkov $m $s"
  done
done
```

**Notes**

- No `MISSING` line means that every model of every seed has its test scores and test metrics.
- An unzip gives every file the time of the unzip. `stage_done.py --stage final` needs a test result that is newer than the frozen record, so it can print `MISSING` for a finished model in a downloaded folder. Then check that `tier1_seed_<seed>/preds/<model>_test.npy` and `tier1_seed_<seed>/metrics/<model>_test.json` exist for every model and seed.
- `runs_log.csv` must have one row per seed with the same dataset id, GPU, Python, torch and CUDA versions.
- `tier1_seed_<seed>/logs/test_access.log` must have one line per model (6 lines). More lines mean that the test gate was opened again, for example by a final stage that failed and was run again. Check in `mlflow.db` that the dev stage of that model did not run again in between, so that the frozen threshold and model stayed the same.

### 7.3 Keep a backup of the pooled files of Colab

```
cp -r fraud_baselines_from_github_tuned_t4/tier1_multiseed fraud_baselines_from_github_tuned_t4/tier1_multiseed_colab
cp -r sparkov_from_github_tuned_t4/tier1_multiseed sparkov_from_github_tuned_t4/tier1_multiseed_colab
```

The pooling of 7.4 overwrites `tier1_multiseed/`. The backup keeps the files of the Colab session for the comparison in 7.5. Never change the files in `tier1_seed_<seed>/`.

### 7.4 Run the pooling on the local machine

Run the two loops of Step 5 with `OUT_ROOT=./fraud_baselines_from_github` and `OUT_ROOT=./sparkov_from_github`, and `RUN_SUFFIX=tuned_t4`. Then run the supplementary K grid of Sparkov, which the notebook does not run:

```
FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_from_github RUN_SUFFIX=tuned_t4 \
  uv run python scripts/review_budget_seeds.py --seeds 95 96 97 98 99 --k-grid 4 6 13 39 65 129
```

**Notes**

- The reported CIs use `--n-boot 10000` for `aggregate_seeds`, `review_budget_seeds` and `eval_card_groups`. On a CPU, `aggregate_seeds.py` then takes about 26 min on IEEE-CIS and 85 min on Sparkov. The bootstrap seed is fixed, so a rerun gives the same numbers.
- The reference band, the threshold rules, the daily BLOCK counts, the summary of every reported number and the figures follow with the commands of Step 4 of `REPRODUCTION_FROM_RESULTS.md`.
- `review_budget_seeds.py --k-grid ...` ends with exit code 1 even when it succeeds, because it stops with `raise SystemExit("<message>")`. Check that `review_budget_extra_k.csv` and `review_budget_recall_ci_extra_k.csv` were written.

### 7.5 Compare with the pooled files of Colab

```
uv run python - <<'EOF'
from pathlib import Path
import numpy as np, pandas as pd
for root in ["fraud_baselines_from_github_tuned_t4", "sparkov_from_github_tuned_t4"]:
    for old in sorted(Path(root, "tier1_multiseed_colab").glob("*.csv")):
        new = Path(root, "tier1_multiseed", old.name)
        a, b = pd.read_csv(old), pd.read_csv(new)
        num = a.select_dtypes("number").columns
        same = a.shape == b.shape and a.drop(columns=num).equals(b.drop(columns=num))
        diff = np.nanmax(np.abs(a[num].values - b[num].values)) if same and len(num) else None
        print(root, old.name, "same layout" if same else "LAYOUT DIFFERS", "max diff", diff)
EOF
```

A maximum difference of 0 in every file means that the local pooling reproduces the Colab pooling. With `--n-boot 10000` the CI columns differ from the Colab files, which used 1,000 draws and a CI per seed, and some files change layout. Every point estimate must still match. `None` means that the file has only text columns, for example `seed_bootstrap_table_formatted.csv`. Its text is then compared in full. A file that exists only on one side (for example the `*_extra_k.csv` files) has no partner in the backup and is not listed.

### 7.6 Read the numbers for the report

| Question | File in `tier1_multiseed/` | Columns |
|---|---|---|
| PR AUC and recall at fixed FPR, mean ± std over seeds and 95% CI | `seed_bootstrap_table_formatted.csv` | one block for mean ± std, one block for the CI |
| Is one model better than the reference model? | `pairwise_significance.csv` | `reference`, `diff`, `ci_low`, `ci_high`, `significant` |
| FPR drift over the four test windows | `rolling_windows.csv`, `rolling_windows_ci.csv` | `fpr_ratio_lo`, `fpr_ratio_hi`, `recall_lo`, `recall_hi` |
| Three zones under each daily budget K | `review_budget.csv` | `recall_block`, `recall_warn`, `recall_cum`, `recall_policy_a`, `fpr_block`, `precision_warn`, `fpr_cum`, `precision_cum`, `recall_amount`, `missed_amount`, `missed_amount_policy_a`, `n_days` |
| CI of the three zones and the gain over policy A | `review_budget_recall_ci.csv` | `ci_low`, `ci_high`, `diff_vs_a_low`, `diff_vs_a_high` |
| Workload of the reviewers | `review_workload_split.csv` | `alerts_per_day`, `block_per_day`, `block_false_per_day`, `warn_per_day` |
| Card groups | `by_card_group.csv`, `by_card_group_ci.csv` | `recall`, `fpr`, `pr_auc` per seed, CI bounds per model and group |
| Other WARN rules | `fixed_warn_threshold.csv`, `segmented_warn.csv`, `one_warn_per_card.csv` | one row per seed, model and K (and `rule`) |
| Model ranking (IEEE-CIS only) | `rank_agreement.csv` | `rho` with a CI over test days |
| Supplementary K grid (Sparkov) | `review_budget_extra_k.csv`, `review_budget_recall_ci_extra_k.csv` | as `review_budget*.csv` |

**Notes**

- Take every reported number from these files, not from the printed output of a script. Note the file and the column of each number, so that it can be checked later.
- Report the std over seeds and the two-level CI separately. Do not add them.
- Every threshold is chosen on validation. The test set gives only the reported numbers.
- A later fix of an analysis script needs only 7.3 to 7.5 again. The T4 scores stay the same.
