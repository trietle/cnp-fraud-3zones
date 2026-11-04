#!/usr/bin/env bash
# Train all seeds and all six models on this machine, one after another.
# First IEEE-CIS, then Sparkov. Finished stages are skipped, so run it again after an interruption.
#
#   bash scripts/run_local.sh
#   SEEDS="95 96" bash scripts/run_local.sh      only some seeds
#   FORCE=1 bash scripts/run_local.sh            train again, even when a model is saved
#   SUFFIX=laptop6 bash scripts/run_local.sh     other results folder
#
# Results: ./fraud_baselines_out_<SUFFIX>/ (IEEE-CIS) and ./sparkov_out_<SUFFIX>/ (Sparkov).
# Logs: ./run_local_<dataset>_<SUFFIX>.log. Do not mix these seeds with Colab seeds.
set -euo pipefail

SEEDS="${SEEDS:-95 96 97 98 99}"
SUFFIX="${SUFFIX:-laptop5}"
FORCE="${FORCE:-0}"
MODELS=(logreg_embed lightgbm xgboost catboost mlp resnet_attn)

export RUN_SUFFIX="$SUFFIX"

train_dataset()
{
  for s in $SEEDS
  do
    for m in "${MODELS[@]}"
    do
      if [ "$FORCE" = "1" ]
      then
        uv run python scripts/run_baseline.py model="$m" seed="$s" experiment=zones ++resume=false
        uv run python scripts/run_baseline.py model="$m" seed="$s" experiment=zones \
          stage=final final_eval=true
      else
        uv run python scripts/stage_done.py --stage dev --model "$m" --seed "$s" \
          || uv run python scripts/run_baseline.py model="$m" seed="$s" experiment=zones
        uv run python scripts/stage_done.py --stage final --model "$m" --seed "$s" \
          || uv run python scripts/run_baseline.py model="$m" seed="$s" experiment=zones \
            stage=final final_eval=true
      fi
      uv run python scripts/analyze_zones.py --model "$m" --seed "$s"
    done
    uv run python scripts/calibrate_scores.py --seed "$s"
  done
}

echo "=== IEEE-CIS | seeds $SEEDS | suffix $SUFFIX | force $FORCE ==="
(unset FRAUD_DATASET OUT_ROOT; train_dataset) 2>&1 | tee "run_local_ieee-cis_${SUFFIX}.log"

echo "=== Sparkov | seeds $SEEDS | suffix $SUFFIX | force $FORCE ==="
(export FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_out; train_dataset) \
  2>&1 | tee "run_local_sparkov_${SUFFIX}.log"

echo "[OK] Done. Results in fraud_baselines_out_${SUFFIX}/ and sparkov_out_${SUFFIX}/"
