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

## Next steps (not implemented yet)
Baseline training, zone analysis, and WARN-zone XAI.

## Step 2: prepare the data (chronological 80/10/10 split)
```
uv run python scripts/prepare_data.py           # -> datasets/processed/temporal_80_10_10/{train,val,test}.csv + fingerprint.json
uv run python scripts/prepare_data.py --force   # overwrite an existing split
```
Set `FRAUD_DATA_ROOT` to move the `datasets/` root elsewhere.

## Step 3: train the baselines (dev stage, never reads test)
Logistic regression first, then LightGBM.
```
uv run python scripts/run_baseline.py model=logreg seed=95 experiment=zones
uv run python scripts/run_baseline.py model=lightgbm seed=95 experiment=zones
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Outputs: `results/{models,predictions,frozen}/`, and the run in `mlflow.db`. Hydra overrides work as `key=value` (for example `threshold.strategy=max_mcc`).

## Next steps (not implemented yet)
Zone analysis (BLOCK/WARN/ALLOW) and WARN-zone XAI.
