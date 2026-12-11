# cnp-fraud-3zones

This project studies card-not-present (CNP) fraud detection with a three-zone decision policy called BLOCK, WARN and ALLOW. The main dataset is IEEE-CIS. The synthetic Sparkov dataset serves as a negative control. Six scoring models are trained with five seeds each. Everything runs from the terminal with uv. The notebooks in `notebooks/` are Colab launchers only and hold no project code.

## Zone definition

The three zones split the test transactions by fraud score and by daily review capacity.

- **BLOCK** holds transactions with a score at or above a threshold. The threshold is chosen on the validation set at a false positive rate (FPR) of 0.1%. Blocking is automatic and uses no review capacity.
- **WARN** holds, for each day, the K highest scoring transactions that are not BLOCK. K is the daily review budget and takes the values 30, 50, 100, 300, 500 and 1000.
- **ALLOW** holds all other transactions.

The final stage scores the test set after the dev stage freezes its validation threshold. The analysis scripts then read the saved scores and test labels. They choose static thresholds on validation and replay rolling rules using labels available under the specified delay.

## Where to start

| Goal | Guide |
|---|---|
| Run the full pipeline on a local machine or a cloud VM | `REPRODUCTION_LOCAL.md` |
| Run the full pipeline as it was run for the reported results (Colab T4 and Google Drive) | `REPRODUCTION_COLAB.md` |
| Reproduce every pooled result, the summary of the reported numbers and the figures from the trained results, without training and without a GPU | `REPRODUCTION_FROM_RESULTS.md` |

Each guide lists every command in order. This README gives only the overview.

## Setup

Activate a Python 3.13 environment and tell uv to install into it. Without the variable `UV_PROJECT_ENVIRONMENT`, uv creates its own `.venv` folder in the repository.

```
export UV_PROJECT_ENVIRONMENT=<path of the active environment>
uv sync --inexact
uv run ruff check .
```

The command `uv sync --inexact` installs the exact versions from `uv.lock` and keeps other packages that are already in the environment. The project has no unit tests. `scripts/smoke_test.sh` runs the pooling scripts on finished results as a quick check.

## Pipeline in short

1. Download the raw data: `scripts/download_ieee_cis.py`, `scripts/download_sparkov.py` and `scripts/convert_sparkov.py`. A Kaggle token is required.
2. Build the chronological 80/10/10 split and the preprocessing cache: `scripts/prepare_data.py`. Set `FRAUD_DATASET=sparkov` for Sparkov.
3. Tune the hyperparameters (optional): `scripts/run_hpo.py`. The configs in `configs/model/` and `configs/tuned/sparkov/` already hold the tuned values.
4. Train and evaluate one seed: `scripts/run_seed.sh <seed>`. For each model it runs the dev stage, the final stage on the test set and the zone analysis, then the calibration check. Finished stages are skipped. `scripts/run_local.sh` runs all seeds and both datasets in a row.
5. Pool the seeds: `scripts/aggregate_seeds.py`, `scripts/review_budget_seeds.py` and the other analysis scripts listed below.

The IEEE-CIS split has 472,432 train rows, 59,054 validation rows and 59,054 test rows. The test set spans 21.1 days over 22 calendar days.

## Folder layout

```
<project root>/datasets/                  raw data and splits (FRAUD_DATA_ROOT overrides it)
    <dataset>/                            raw files (ieee-cis, sparkov)
    <dataset>/processed/                  train, val and test parquet files and fingerprint.json
    <dataset>/processed/prep/             preprocessing cache, built by prepare_data.py
<OUT_ROOT>_<RUN_SUFFIX>/                  results folder
    mlflow.db                             MLflow run history
    mlruns/                               MLflow artifacts
    tier1_seed_<seed>/models/             one file per model, checkpoints/<model>/last.pt for the networks
    tier1_seed_<seed>/preds/              <model>_val.npy and <model>_test.npy
    tier1_seed_<seed>/metrics/            <model>.json, <model>_frozen.json, <model>_test.json and the analysis files
    tier1_seed_<seed>/plots/
    tier1_seed_<seed>/logs/               test_access.log
    tier1_seed_<seed>/hpo/                Optuna study databases and summaries
    tier1_multiseed/                      files that pool several seeds
```

| Variable | Meaning | Default |
|---|---|---|
| `OUT_ROOT` | base of the results folder | `./fraud_baselines_out` |
| `RUN_SUFFIX` | name of the run, added to the folder name | `cli` |
| `FRAUD_DATA_ROOT` | data folder | `<project root>/datasets` |
| `FRAUD_DATASET` | dataset, `ieee-cis` or `sparkov` | `ieee-cis` |

All paths are derived from these variables, so a run moves to another machine without code changes.

## Models

| Model | Type |
|---|---|
| `logreg_embed` | Logistic regression on category embeddings and quantile numerics (torch) |
| `lightgbm`, `xgboost`, `catboost` | Gradient boosted decision trees |
| `mlp` | Multilayer perceptron with embeddings and periodic linear ReLU (PLR) numeric embeddings |
| `resnet_attn` | Residual blocks with token attention, embeddings and PLR |

## Repository map

| Path | Content |
|---|---|
| `src/fraud_exp/data/` | loading, temporal split, preprocessing and its cache |
| `src/fraud_exp/models/` | the six models, with the networks in `neural/` |
| `src/fraud_exp/training/` | torch trainer, callbacks and checkpoints |
| `src/fraud_exp/experiments/` | config, test gate, folder layout, HPO and MLflow tracking |
| `src/fraud_exp/evaluation/` | metrics, thresholds, calibration, review budget, card groups and statistics |
| `src/fraud_exp/zones.py` | zone rule, FPR targets and the K grid |
| `configs/` | Hydra configs: `data/`, `model/`, `hpo/` and `tuned/sparkov/` |
| `scripts/` | command line entry points (see below) |
| `notebooks/` | Colab launchers for the HPO and the final runs on both datasets |

Scripts by role:

| Role | Scripts |
|---|---|
| Data | `download_ieee_cis.py`, `download_sparkov.py`, `convert_sparkov.py`, `prepare_data.py`, `check_cache.py`, `download_results.py` |
| Training | `run_baseline.py`, `run_hpo.py`, `run_seed.sh`, `run_local.sh`, `stage_done.py`, `colab_run.sh`, `colab_hpo.sh` |
| Per seed analysis | `analyze_zones.py`, `calibrate_scores.py` |
| Pooled analysis | `aggregate_seeds.py`, `review_budget_seeds.py`, `eval_card_groups.py`, `block_per_day.py`, `threshold_null_band.py`, `threshold_rules.py`, `fixed_warn_threshold.py`, `segmented_warn.py`, `one_warn_per_card.py`, `card_precision.py`, `rank_agreement.py`, `smoke_test.sh` |
| Summary and figures | `summarize_results.py`, `plot_results.py` |

## Results (IEEE-CIS test set, five seeds)

The values are the mean ± std over the seeds 95 to 99 of the Colab T4 run. `scripts/download_results.py` downloads this run to `fraud_baselines_from_github_tuned_t4/`. The std over seeds measures training noise alone. The 95% confidence interval of the mean over seeds comes from a two-level bootstrap with 10,000 draws (`--n-boot 10000`). Each draw resamples the test days (in whole days) and, independently, the seeds. The CI therefore holds both the training noise and the noise of the finite test set.

| Model | PR AUC | 95% CI | Recall at FPR 1% | 95% CI |
|---|---|---|---|---|
| `logreg_embed` | 0.429 ± 0.008 | [0.387, 0.470] | 0.359 ± 0.013 | [0.328, 0.389] |
| `lightgbm` | 0.595 ± 0.004 | [0.553, 0.631] | 0.523 ± 0.006 | [0.487, 0.556] |
| `xgboost` | 0.607 ± 0.005 | [0.568, 0.640] | 0.541 ± 0.008 | [0.509, 0.571] |
| `catboost` | 0.592 ± 0.005 | [0.544, 0.635] | 0.525 ± 0.005 | [0.485, 0.563] |
| `mlp` | 0.511 ± 0.021 | [0.459, 0.558] | 0.458 ± 0.020 | [0.417, 0.500] |
| `resnet_attn` | 0.492 ± 0.014 | [0.445, 0.537] | 0.441 ± 0.022 | [0.399, 0.483] |

`scripts/aggregate_seeds.py` writes these values to `tier1_multiseed/seed_bootstrap_table_formatted.csv`. That file also holds the recall at FPR 0.1%, 0.5% and 5%.

## Notes

- The frozen threshold stores the hash of the config. The final stage stops if the config changed after the dev stage. In that case, run the dev stage again.
- A model has one file per seed folder. To keep two variants of one model, use a different `RUN_SUFFIX` for each variant.
- CatBoost uses the GPU by default, and GPU runs are not bit identical. For exact reproducibility add `model.params.task_type=CPU`.
- The package `kaggle` needs `six`, which is listed as a dependency.
- The expected calibration error (ECE) on validation, averaged over the five seeds, is 0.265 for `logreg_embed`, 0.070 for `mlp` and 0.033 for `resnet_attn`. The trees stay at or below 0.010. The scores of the neural models are therefore not probabilities. The zones use score ranks, so the ECE has no effect on the zones.
