# cc-fraud-3zones-xai

IEEE-CIS fraud detection with three decision zones (PASS / WARN / BLOCK) and SHAP explanations on the WARN zone. Everything runs from the terminal with uv; there are no notebooks.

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
