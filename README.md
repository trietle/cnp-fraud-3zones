# cc-fraud-3zones-xai

IEEE-CIS fraud detection with three decision zones (BLOCK / WARN / ALLOW) and SHAP explanations on the WARN zone. Everything runs from the terminal with uv; there are no notebooks.

## Setup
```
uv sync
uv run ruff check .
```

## Step 1: download the data
Needs a Kaggle token at `~/.kaggle/access_token` or `~/.kaggle/kaggle.json`.
```
uv run python scripts/download_ieee_cis.py      # -> datasets/ieee-cis/
```

## Step 2: prepare the data (chronological 80/10/10 split)
```
uv run python scripts/prepare_data.py           # -> datasets/processed/temporal_80_10_10/{train,val,test}.csv + fingerprint.json
uv run python scripts/prepare_data.py --force   # overwrite an existing split
```
Set `FRAUD_DATA_ROOT` to move the `datasets/` root elsewhere.

## Step 3: train the models (dev stage, never reads test)
Six models, each with the tuned parameters of the reference notebook: `logreg_embed`, `lightgbm`, `xgboost`, `catboost`, `mlp`, `resnet_attn`. The config for each is `configs/model/<name>.yaml`.
```
uv run python scripts/run_baseline.py model=logreg_embed seed=95 experiment=zones
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Outputs: `results/{models,predictions,frozen}/`, and the run in `mlflow.db`. Hydra overrides work as `key=value` (for example `threshold.strategy=max_mcc`). CatBoost uses the GPU by default and is not bit identical between runs; use `model.params.task_type=CPU` for exact reproducibility.

## Step 4: BLOCK / WARN / ALLOW zone analysis
BLOCK = score at or above a threshold chosen on validation at FPR 0.1%. WARN = the K highest-scoring non-BLOCK transactions per day (daily review budget). ALLOW = the rest. Thresholds come from validation only.
```
uv run python scripts/run_baseline.py model=logreg_embed seed=95 experiment=zones stage=final final_eval=true
uv run python scripts/analyze_zones.py --model logreg_embed --seed 95
```
The final stage reads the test set once and logs the access in `results/test_access.log`. The analysis writes `results/analysis/<run key>/{recall_at_fpr,zones}.csv`.

## Step 5: XAI on the WARN zone
Explains up to 1000 WARN rows (K=300 per day) and a random control sample of the same size on the test set. Trees (LightGBM, XGBoost, CatBoost) use TreeSHAP and networks use integrated gradients. Needs the dev and final runs of the same model.
```
uv run python scripts/xai_warn.py --model logreg_embed --seed 95
```
Writes `results/analysis/<run key>/xai_warn_metrics.csv` and `xai_warn_importance.npz`.
