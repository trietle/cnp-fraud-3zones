# cc-fraud-3zones-xai

This project detects fraud on the IEEE-CIS dataset with three decision zones called BLOCK, WARN and ALLOW. It also explains the model scores in the WARN zone with TreeSHAP and integrated gradients. Everything runs from the terminal with uv, and there are no notebooks.

Run every command from the repository root. Each step needs the output of the step before it.

## Zone definition

The three zones split the test transactions by fraud score and by daily review capacity.

- **BLOCK** holds transactions with a score at or above a threshold. The threshold is chosen on the validation set at a false positive rate (FPR) of 0.1%. Blocking is automatic and uses no review capacity.
- **WARN** holds, for each day, the K highest scoring transactions that are not BLOCK. K is the daily review budget and takes values from 30 to 1000.
- **ALLOW** holds all other transactions.

Every threshold is chosen on the validation set. The test set is read once, in the final stage.

## Output folders

All inputs and outputs follow one folder structure. The default root is on the local disk.

```
<OUT_ROOT>/datasets/                      raw data and the split, default ./fraud_baselines_out/datasets/
<OUT_ROOT>_<RUN_SUFFIX>/                  results folder, default ./fraud_baselines_out_cli/
  mlflow.db                               MLflow run history
  mlruns/                                 MLflow artifacts
  tier1_seed_<seed>/
    models/    one file per model (lightgbm.txt, xgboost.json, catboost.cbm, and .pt for the networks)
    models/checkpoints/<model>/last.pt    training checkpoint, used to resume the networks
    preds/     <model>_val.npy and <model>_test.npy
    metrics/   <model>.json, <model>_frozen.json, <model>_test.json, recall_at_fpr.csv, zones.csv,
               xai_warn_metrics.csv, xai_warn_importance.npz, xai_metrics.csv,
               xai_attributions.npz, xai_ood_check.csv, calibration_crossfit.csv, platt_*.csv
    plots/
    logs/      test_access.log
    hpo/       Optuna study databases, <study>_trials.csv and <study>_summary.json
  prep_tier1/<key>/                       preprocessing cache, shared by all seeds
  tier1_multiseed/                        files that pool several seeds
```

Two environment variables set the location. `OUT_ROOT` is the base folder and its default is `./fraud_baselines_out`. `RUN_SUFFIX` is added to the results folder name and its default is `cli`. The variable `FRAUD_DATA_ROOT` can point the data to another place. All paths are derived from these variables, so nothing else needs to change when the project runs on another machine.

The files `recall_at_fpr.csv`, `zones.csv` and `xai_warn_metrics.csv` hold the rows of all models. A new run of a model replaces only its own rows. The scripts `analyze_zones.py` and `xai_warn.py` also accept `--out-root` and `--run-suffix`, and `run_baseline.py` accepts the overrides `out_root=...` and `run_suffix=...`.

## Run on another machine (Colab or Kaggle)

The local run and the Colab or Kaggle run use the same code and the same structure. Only the root folder differs. This section was not tested yet.

1. Clone the repository and run `uv sync`.
2. Set `OUT_ROOT` to a folder that survives the session, for example a mounted Google Drive folder such as `/content/drive/MyDrive/fraud_baselines/fraud_baselines`. On Kaggle, use a folder in `/kaggle/working`.
3. Set `RUN_SUFFIX` to a name for this machine, for example `colab_l4`. The results then go to `fraud_baselines_colab_l4/` next to the local `fraud_baselines_cli/`.
4. Run Steps 1 and 2 once, then `bash scripts/run_seed.sh <seed>`.

To compare two machines, read the same file names in the two results folders, for example `tier1_seed_95/metrics/zones.csv`. The MLflow database is a SQLite file. On a mounted Drive it may be slow or may lock, which has not been checked.

## Setup

Activate a Python 3.13 environment and tell uv to install into it. Without the variable `UV_PROJECT_ENVIRONMENT`, uv creates its own `.venv` folder in the repository.

```
export UV_PROJECT_ENVIRONMENT=<path of the active environment>
uv sync --inexact
uv run ruff check .
```

The command `uv sync --inexact` installs the exact versions from `uv.lock` and keeps other packages that are already in the environment. The versions are the same as in the reference experiments, so results stay comparable across machines. The package `torch` makes the download about 2 GB. The command `uv run` uses the same environment as long as the variable is set. The project uses Python 3.13 and has no tests.

## Step 1: download the data

A Kaggle token at `~/.kaggle/access_token` or `~/.kaggle/kaggle.json` is required. The competition rules must be accepted on kaggle.com.

```
uv run python scripts/download_ieee_cis.py
```

The script writes the raw files to `<OUT_ROOT>/datasets/ieee-cis/`. The largest file is `train_transaction.csv` with 683 MB. The folder is ignored by git.

## Step 2: prepare the data

This step builds a chronological split of 80% train, 10% validation and 10% test.

```
uv run python scripts/prepare_data.py
uv run python scripts/prepare_data.py --force
```

The first command creates the split. The second command overwrites an existing split. Without `--force` the script refuses to overwrite.

The output goes to `<OUT_ROOT>/datasets/processed/temporal_80_10_10/`. It holds `train.csv`, `val.csv`, `test.csv` and `fingerprint.json`. The split has 472,432 train rows, 59,054 validation rows and 59,054 test rows. The test set covers 22 days.

## Step 2b: tune the hyperparameters (optional)

The configs in `configs/model/` already hold the tuned values, so this step is only needed to repeat or extend the search. The header of each model config names the Optuna study that produced its values. The package `optuna==5.0.0` is part of `uv.lock`, so `uv sync --inexact` installs it.

```
uv run python scripts/run_hpo.py model=<name> seed=95 experiment=zones
uv run python scripts/run_hpo.py model=lightgbm seed=95 hpo.n_trials=10
```

The search spaces are in `configs/hpo/<name>.yaml`. The sampler is TPE with seed 95 and the pruner is a median pruner. The budget is 50 trials in total, and the objective is the PR AUC on validation. The test set is never read. A repeated command resumes the study and runs only the missing trials. The study database, the trial table and the summary go to `tier1_seed_<seed>/hpo/`. At the end, the script prints the overrides that reproduce the best trial in the dev stage. To keep the result, copy the values into `configs/model/<name>.yaml`.

CatBoost on the GPU cannot be pruned, so each trial runs to its early stopping point.

## Step 3: train a model (dev stage)

The project has six models. Each model uses hyperparameters tuned with Optuna on the validation set. The config of a model is `configs/model/<name>.yaml`.

| Model | Type |
|---|---|
| `logreg_embed` | Logistic regression on category embeddings and quantile numerics (torch) |
| `lightgbm`, `xgboost`, `catboost` | Gradient boosted decision trees |
| `mlp` | Multilayer perceptron with embeddings and periodic linear ReLU (PLR) numeric embeddings |
| `resnet_attn` | Residual blocks with token attention, embeddings and PLR |

```
uv run python scripts/run_baseline.py model=<name> seed=95 experiment=zones
```

The dev stage never reads the test set. It fits the model on train, applies early stopping on validation and selects a max-F1 threshold on validation. It then freezes the threshold. The script prints the validation metrics and the MLflow run id. It writes the model file to `models/`, the validation scores to `preds/`, and the validation metrics and the frozen threshold to `metrics/`, all inside `tier1_seed_<seed>/`.

Some notes on this command:

- The value `experiment=zones` only names the MLflow experiment. It does not change the training.
- The preprocessing is fitted on train once and cached in `prep_tier1/`, so all seeds and all runs of a model share it. The quantile step uses the fixed seed `prep_seed=95`, so the training seed does not change the features. The cache key holds the dataset id, the preprocessing settings and the library versions, so a change of any of these builds a new entry. Use `prep_cache=false` to switch the cache off and `force_preprocess=true` to rebuild the entry. The test array is written to the cache only in the final stage.
- Overrides use Hydra syntax, for example `threshold.strategy=max_mcc`.
- CatBoost uses the GPU by default, and GPU runs are not bit identical. For exact reproducibility add `model.params.task_type=CPU`.
- To browse the runs, start `uv run mlflow ui --backend-store-uri sqlite:///fraud_baselines_out_cli/mlflow.db`.

## Step 4: final evaluation on the test set

Run this once per model after its dev run. It loads the frozen model and threshold, scores the test set and writes the access to `logs/test_access.log`. It saves the test scores to `preds/` and the test metrics to `metrics/<model>_test.json`.

```
uv run python scripts/run_baseline.py model=<name> seed=95 experiment=zones stage=final final_eval=true
```

## Step 5: zone analysis

This step needs the dev run and the final run of the same model and seed.

```
uv run python scripts/analyze_zones.py --model <name> --seed 95
```

The script prints the recall at fixed FPR values of 0.1%, 0.5%, 1% and 5%. It also prints a zone table for each daily budget K. The output files are `recall_at_fpr.csv` and `zones.csv` in `tier1_seed_<seed>/metrics/`.

## Step 6: explanation of the WARN zone

This step needs the same dev and final runs as Step 5. It explains up to 1000 WARN rows at K=300 and a random control sample of the same size from the test set. Tree models use TreeSHAP and neural models use integrated gradients.

```
uv run python scripts/xai_warn.py --model <name> --seed 95
```

The script prints these explanation metrics:

- faithfulness gain
- comprehensiveness
- sufficiency
- stability
- the number of features that carry 80% of the importance
- the top 10 features

It writes `xai_warn_metrics.csv` and `xai_warn_importance.npz` to `tier1_seed_<seed>/metrics/`.

## All six models for one seed

The script `scripts/run_seed.sh` runs Steps 3 to 7 for all six models. The seed is the first argument and its default is 95. Models listed after the seed restrict the run to those models.

```
bash scripts/run_seed.sh 95
bash scripts/run_seed.sh 96 lightgbm xgboost
```

One model took about 4 to 15 minutes on a laptop with an RTX 4050 GPU. The script stops at the first error.

## Step 7: explanation of a fixed test sample and calibration (per seed)

These two scripts run once per seed after all models are done. `run_seed.sh` calls both scripts.

```
uv run python scripts/xai_sample.py --seed 95
uv run python scripts/calibrate_scores.py --seed 95
```

`xai_sample.py` explains 1000 test rows, up to 300 fraud rows plus random non-fraud rows. The rows are chosen with `XAI_ROW_SEED`, which does not depend on the training seed, so every seed explains the same rows. It writes `xai_metrics.csv`, `xai_attributions.npz`, `xai_agreement_spearman.csv` and `xai_ood_check.csv` to `metrics/` and the plots to `plots/`. The out-of-distribution check repeats the deletion test with values drawn from the training rows instead of the fixed baseline.

`calibrate_scores.py` reports ECE, Brier score and PR AUC before and after isotonic and Platt scaling with a cross fit over the two halves of validation. It also fits Platt scaling on validation only and applies the recall at fixed FPR rule to the calibrated scores.

## Multiple seeds

A single seed gives one number per model. Several training seeds show how much of a difference is noise. We use the seeds 95, 96, 97, 98 and 99. Run one seed at a time with the script above. Stages that are already finished for the current config are skipped (checked by `scripts/stage_done.py`), so after a disconnect the same command continues at the first unfinished stage, and a seed that is complete is not trained again. `FORCE=1 bash scripts/run_seed.sh <seed>` runs every stage again. All seeds must use the same `RUN_SUFFIX` and the same GPU type, because the pooling scripts read one results folder.

```
bash scripts/run_seed.sh 96
bash scripts/run_seed.sh 97
bash scripts/run_seed.sh 98
bash scripts/run_seed.sh 99
```

Each command can run in its own session. In the Colab launcher, set `SEEDS` to the one seed of the session.

Each seed has its own folder `tier1_seed_<seed>/`, so the results of different seeds never collide. After all seeds are done, the pooling scripts read the saved scores and explanations. The scripts train nothing and choose every threshold on validation. Output goes to `tier1_multiseed/`. Every script accepts `--seeds`, `--out-root` and `--run-suffix`.

| Script | Output |
|---|---|
| `aggregate_seeds.py` | mean and std over seeds, bootstrap 95% CI over test days, pairwise tests against the best model, sliding windows on the test set |
| `review_budget_seeds.py` | BLOCK, WARN and ALLOW under each budget K with CI, the workload split, global versus segmented thresholds |
| `ensemble_vote.py` | soft voting of CatBoost, LightGBM and ResNet+attention |
| `eval_card_groups.py` | results for known fraud cards, seen cards, new cards and rows without a uid |
| `xai_seeds.py` | stability of the explanations across seeds, WARN sample against random rows |

```
uv run python scripts/aggregate_seeds.py --seeds 95 96 97 98 99
uv run python scripts/review_budget_seeds.py --seeds 95 96 97 98 99
uv run python scripts/ensemble_vote.py --seeds 95 96 97 98 99
uv run python scripts/eval_card_groups.py --seeds 95 96 97 98 99
uv run python scripts/xai_seeds.py --seeds 95 96 97 98 99
```

The std over seeds measures training noise only. The bootstrap CI measures the uncertainty of the finite test set. The two numbers answer different questions and must not be added. Use `--n-boot 200` for a quick check.

## Results so far (seed 95, test set)

These are single-seed results. Run the pooling scripts of the section above for means, standard deviations and confidence intervals.

| Model | PR AUC | Recall at FPR 0.1% | Recall at FPR 1% | Recall of BLOCK and WARN at K=300 |
|---|---|---|---|---|
| catboost | 0.587 | 0.299 | 0.525 | 0.744 |
| lightgbm | 0.578 | 0.277 | 0.508 | 0.756 |
| xgboost | 0.567 | 0.282 | 0.537 | 0.736 |
| mlp | 0.510 | 0.264 | 0.450 | 0.668 |
| resnet_attn | 0.494 | 0.217 | 0.441 | 0.667 |
| logreg_embed | 0.422 | 0.138 | 0.346 | 0.647 |

## Notes

- The frozen threshold stores the hash of the config. The final stage stops if the config changed after the dev stage. In that case, run the dev stage again.
- A model has one file per seed folder. To keep two variants of one model, use a different `RUN_SUFFIX` for each variant.
- A plain sklearn logistic regression with standardized features was tested and removed. Its test PR AUC was 0.158, and its realized FPR was 2.4% at a target of 0.1%. Extreme values in the V columns raised its scores on the test set. The model `logreg_embed` with quantile numerics fixes this problem and reaches a test PR AUC of 0.422.
- ResNet+attention prints a warning about a non-deterministic attention algorithm. The warning is expected, but it can add variation between runs.
- CatBoost prints a message that PR AUC is not implemented on the GPU. The message is harmless, because the metric runs on the CPU.
- The package `kaggle` needs `six`, which is listed as a dependency.
- The expected calibration error (ECE) of the neural models is high. It is 0.19 for `logreg_embed`, 0.12 for `mlp` and 0.05 for `resnet_attn`. The scores of these models are therefore not probabilities. The zones use score ranks, so the ECE has no effect on the zones.

## Planned work

This part is not implemented yet:

- exploratory data analysis plots
