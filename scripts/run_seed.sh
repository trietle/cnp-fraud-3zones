#!/usr/bin/env bash
# Run the full pipeline for one seed and all six models.
#
# For each model it runs the dev stage, the final stage, the zone analysis and the WARN explanation.
# After the models it explains a fixed test sample (all models together) and checks calibration.
# Usage: bash scripts/run_seed.sh [seed] [model ...]
# Example: bash scripts/run_seed.sh 95
# Example: bash scripts/run_seed.sh 96 lightgbm xgboost
#
# Set OUT_ROOT and RUN_SUFFIX before the command to change the output folder.

set -euo pipefail
cd "$(dirname "$0")/.."

# Use the active Python environment instead of a new .venv folder.
if [ -z "${UV_PROJECT_ENVIRONMENT:-}" ]
then
  ACTIVE_ENV="${CONDA_PREFIX:-${VIRTUAL_ENV:-}}"
  if [ -n "$ACTIVE_ENV" ]
  then
    export UV_PROJECT_ENVIRONMENT="$ACTIVE_ENV"
  fi
fi

SEED="${1:-95}"
shift || true
MODELS=("$@")
if [ "${#MODELS[@]}" -eq 0 ]
then
  MODELS=(logreg_embed lightgbm xgboost catboost mlp resnet_attn)
fi

for m in "${MODELS[@]}"
do
  echo "=== model $m, seed $SEED: dev stage ==="
  uv run python scripts/run_baseline.py model="$m" seed="$SEED" experiment=zones

  echo "=== model $m, seed $SEED: final stage ==="
  uv run python scripts/run_baseline.py model="$m" seed="$SEED" experiment=zones \
    stage=final final_eval=true

  echo "=== model $m, seed $SEED: zone analysis ==="
  uv run python scripts/analyze_zones.py --model "$m" --seed "$SEED"

  echo "=== model $m, seed $SEED: WARN explanation ==="
  uv run python scripts/xai_warn.py --model "$m" --seed "$SEED"
done

echo "=== seed $SEED: explanation of the fixed test sample ==="
uv run python scripts/xai_sample.py --seed "$SEED" --models "${MODELS[@]}"

echo "=== seed $SEED: calibration ==="
uv run python scripts/calibrate_scores.py --seed "$SEED"

echo "=== done: seed $SEED, models ${MODELS[*]} ==="
