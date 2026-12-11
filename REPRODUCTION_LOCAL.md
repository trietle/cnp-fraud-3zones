# Reproduction on a local machine or a cloud VM

This file gives the full pipeline with local commands only. It needs no Colab and no Google Drive. It works on a laptop, a workstation or any cloud VM, with an NVIDIA GPU or on the CPU only. Run every command from the repository root. Each step needs the output of the step before it. The run of the paper used Colab, see `REPRODUCTION_COLAB.md`.

The two datasets are IEEE-CIS (main) and Sparkov (negative control). The six models are `logreg_embed`, `lightgbm`, `xgboost`, `catboost`, `mlp` and `resnet_attn`. The final seeds are 95, 96, 97, 98 and 99.

| Step | Main command |
|---|---|
| 0. Setup | `uv sync --inexact` |
| 1. Download | `scripts/download_ieee_cis.py`, `scripts/download_sparkov.py` |
| 2. Split and preprocessing cache | `scripts/prepare_data.py` |
| 3. Hyperparameter optimisation (optional) | `scripts/run_hpo.py` |
| 4. Final seeds | `scripts/run_seed.sh` |
| 5. Pooling and three zones analysis | `scripts/aggregate_seeds.py` and others |
| 6. Logging | written by the scripts |

## Folders and variables

Only three variables change between machines. Every path is derived from them.

| Variable | Meaning | Default |
|---|---|---|
| `OUT_ROOT` | base of the results folder | `./fraud_baselines_out` |
| `RUN_SUFFIX` | name of the run, added to the folder name | `cli` |
| `FRAUD_DATA_ROOT` | data folder | `./datasets` |

The results folder is `<OUT_ROOT>_<RUN_SUFFIX>`. `FRAUD_DATASET=sparkov` selects Sparkov. Without it the dataset is IEEE-CIS. This file uses the folders below.

| | IEEE-CIS | Sparkov |
|---|---|---|
| `FRAUD_DATASET` | not set | `sparkov` |
| `OUT_ROOT` for HPO | `./hpo_ieee` | `./hpo_sparkov` |
| `OUT_ROOT` for the final seeds | `./results_ieee` | `./results_sparkov` |
| `RUN_SUFFIX` | `local` | `local` |

On a cloud VM, put `OUT_ROOT` and the data on a disk that survives the session.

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
- The project itself is installed in editable mode. Run `uv sync` only from the checkout you work in. A sync from another copy of the repository points the environment to that copy.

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
- `check_cache.py` only reads. It checks the rows, the row ids, the columns and the hashes of every split. Training also checks the hashes and stops on a stale cache.
- With the Kaggle files, the split ids in `fingerprint.json` are `cb4e4ec32913` (IEEE-CIS) and `e46b8d439dff` (Sparkov), the ids of the T4 runs in `runs_log.csv`.

## Step 3: hyperparameter optimisation (optional)

The repository already holds the tuned values of the paper, so this step is only needed to repeat or extend the search.

**Command**

```
for m in logreg_embed lightgbm xgboost catboost mlp resnet_attn
do
  OUT_ROOT=./hpo_ieee RUN_SUFFIX=local \
    uv run python scripts/run_hpo.py model=$m seed=95 experiment=zones
  FRAUD_DATASET=sparkov OUT_ROOT=./hpo_sparkov RUN_SUFFIX=local \
    uv run python scripts/run_hpo.py model=$m seed=95 experiment=zones
done
```

**Output**

`<OUT_ROOT>_local/tier1_seed_95/hpo/` holds, for each model, the Optuna database, `<study>_trials.csv`, `<study>_summary.json`, `<study>_rerank.json` and `<study>_tuned.yaml`.

**Notes**

- The search spaces are in `configs/hpo/<model>.yaml`. The sampler is TPE with seed 95. The pruner is a median pruner. The budget is 50 finished trials per model. The objective is PR AUC on validation. The test set is never read.
- Re-ranking: the 5 best complete trials are trained again on seeds 1, 2 and 3. The trial with the best mean validation PR AUC is kept.
- `hpo.n_trials=2 hpo.rerank_n=0` gives a short test run. A repeated command resumes the study and runs only the missing trials.
- Store the chosen values in `configs/model/<model>.yaml` (IEEE-CIS) or `configs/tuned/sparkov/<model>.yaml` (Sparkov, taken from `<study>_tuned.yaml`).

## Step 4: final seeds

**Command**

```
for s in 95 96 97 98 99
do
  OUT_ROOT=./results_ieee RUN_SUFFIX=local \
    bash scripts/run_seed.sh $s 2>&1 | tee run_ieee_seed$s.log
  FRAUD_DATASET=sparkov OUT_ROOT=./results_sparkov RUN_SUFFIX=local \
    bash scripts/run_seed.sh $s 2>&1 | tee run_sparkov_seed$s.log
done
```

`run_seed.sh` runs for each model the dev stage, the final stage and the zone analysis, and then the calibration check. The single commands are:

```
uv run python scripts/run_baseline.py model=<model> seed=<seed> experiment=zones
uv run python scripts/run_baseline.py model=<model> seed=<seed> experiment=zones stage=final final_eval=true
uv run python scripts/analyze_zones.py --model <model> --seed <seed>
uv run python scripts/calibrate_scores.py --seed <seed>
```

**Output**

`<OUT_ROOT>_local/tier1_seed_<seed>/`, with:

- `models/`: one model file per model and the checkpoints of the networks
- `preds/`: `<model>_val.npy` and `<model>_test.npy`
- `metrics/`: `<model>.json`, `<model>_frozen.json`, `<model>_test.json`, `zones.csv`, `recall_at_fpr.csv`, `calibration_crossfit.csv`, `platt_*.csv`
- `logs/`: `test_access.log`

**Notes**

- The dev stage fits on train, uses early stopping on validation and freezes a max F1 threshold on validation. It never reads the test set.
- The final stage loads the frozen model and threshold and scores the test set once. The frozen file stores the config hash, so the final stage stops when the config changed after the dev stage.
- Finished stages are skipped (`scripts/stage_done.py`), so the same command continues after an interruption. `FORCE=1` trains again.
- Hardware: an NVIDIA GPU is used when it exists. Without it the models run on the CPU. The networks use `device: auto`. XGBoost and CatBoost retry on the CPU when the GPU fit fails. The time on the CPU was not measured.
- Time: one model took 4 to 15 minutes on a local machine with an RTX 4050 Laptop GPU (README).
- `scripts/run_local.sh` does this step for all seeds of both datasets in one command. It fixes the output folders to `./fraud_baselines_out_<SUFFIX>/` and `./sparkov_out_<SUFFIX>/`, so `OUT_ROOT` cannot be changed there.

## Step 5: pooling and three zones analysis

**Command**

IEEE-CIS:

```
for s in aggregate_seeds review_budget_seeds eval_card_groups rank_agreement \
         card_precision fixed_warn_threshold segmented_warn one_warn_per_card
do
  OUT_ROOT=./results_ieee RUN_SUFFIX=local \
    uv run python scripts/$s.py --seeds 95 96 97 98 99
done
```

Sparkov:

```
for s in aggregate_seeds review_budget_seeds eval_card_groups card_precision \
         fixed_warn_threshold segmented_warn one_warn_per_card
do
  FRAUD_DATASET=sparkov OUT_ROOT=./results_sparkov RUN_SUFFIX=local \
    uv run python scripts/$s.py --seeds 95 96 97 98 99
done
FRAUD_DATASET=sparkov OUT_ROOT=./results_sparkov RUN_SUFFIX=local \
  uv run python scripts/review_budget_seeds.py --seeds 95 96 97 98 99 --k-grid 4 6 13 39 65 129
```

**Output**

`<OUT_ROOT>_local/tier1_multiseed/`, for example `seed_bootstrap_table.csv`, `rolling_windows_ci.csv`, `review_budget.csv`, `review_budget_recall_ci.csv`, `by_card_group.csv` and `segmented_warn.csv`.

**Notes**

- The pooling scripts train nothing. They read the saved scores and choose every threshold on validation.
- Zones: BLOCK is score at or above `t_block`, chosen on validation at a target FPR. WARN is the K highest scores per day among the rest. ALLOW is all other rows. The budget K takes the values 30, 50, 100, 300, 500 and 1000.
- The std over seeds measures training noise. Each CI is a two-level bootstrap: every draw resamples the test days and the seeds. The default is `--n-boot 1000`. The reported CIs use `--n-boot 10000`. Use `--n-boot 200` only for a quick check.
- `rank_agreement` is IEEE-CIS only. The extra K grid 4 to 129 keeps the ratio of K to the daily number of frauds equal to that of IEEE-CIS.
- `review_budget_seeds.py --k-grid ...` ends with exit code 1 even when it succeeds. Check that `review_budget_extra_k.csv` and `review_budget_recall_ci_extra_k.csv` were written.
- `bash scripts/smoke_test.sh` runs the same pooling on the folders of `run_local.sh` with a small bootstrap.
- The daily BLOCK counts (`block_per_day.py`), reference bands (`threshold_null_band.py`), and threshold rules (`threshold_rules.py`) also run on local results. Use the corresponding commands in Steps 3, 4, and 5 of `REPRODUCTION_FROM_RESULTS.md` with `OUT_ROOT=./results_ieee` or `OUT_ROOT=./results_sparkov` and `RUN_SUFFIX=local`.
- `summarize_results.py` requires `runs_log.csv` to verify the split fingerprint. The Colab notebooks write that file. `plot_results.py` reads the summary CSV and pooled analysis files.

## Step 6: logging

| Log | Location | Content |
|---|---|---|
| Printed output | `run_<dataset>_seed<seed>.log` (from `tee` in Step 4) | everything printed during the run |
| Test access | `tier1_seed_<seed>/logs/test_access.log` | one line per opening of the test gate |
| MLflow | `<results>/mlflow.db`, `<results>/mlruns/` | parameters and metrics of every run |
| Optuna | `tier1_seed_95/hpo/` of the HPO folder | studies, trial tables, summaries, re-ranking |

**Notes**

- `<results>` is `<OUT_ROOT>_<RUN_SUFFIX>`.
- `logs/run.log` and `runs_log.csv` are written by the Colab notebooks only. The `tee` file replaces them in a local run.
- Browse the runs with `uv run mlflow ui --backend-store-uri sqlite:///results_ieee_local/mlflow.db`.

## Notes on reproducibility

- The versions of all packages are pinned in `uv.lock`. The preprocessing cache is checked by hash.
- GPU type, CatBoost on the GPU and the attention layer of `resnet_attn` are not bit identical between runs. Add `model.params.task_type=CPU` for an exact CatBoost run. The numbers of a local run are therefore not expected to equal the paper numbers in every digit.
- The numbers of the paper come from the Colab T4 runs only. Keep a local run in its own results folder and never mix its seeds with T4 seeds.
