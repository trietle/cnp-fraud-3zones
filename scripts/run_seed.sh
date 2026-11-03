#!/usr/bin/env bash
# Run the full pipeline for one seed and all six models.
#
# For each model it runs the dev stage, the final stage, the zone analysis and the WARN explanation.
# After the models it explains a fixed test sample (all models together) and checks calibration.
# Stages that are already finished for the current config are skipped. FORCE=1 runs them again.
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

# A finished stage is skipped, so a seed can be started again after a disconnect and a seed that is
# already done is not trained a second time. FORCE=1 runs every stage again. A stage counts as done
# only when its files exist and the frozen threshold has the hash of the current config.
FORCE="${FORCE:-0}"
done_stage()
{
  [ "$FORCE" != "1" ] && uv run python scripts/stage_done.py "$@"
}

RAN_ANY=0
for m in "${MODELS[@]}"
do
  REDO=0
  if done_stage --stage dev --model "$m" --seed "$SEED"
  then
    echo "=== model $m, seed $SEED: dev stage already done, skipped ==="
  else
    echo "=== model $m, seed $SEED: dev stage ==="
    uv run python scripts/run_baseline.py model="$m" seed="$SEED" experiment=zones
    REDO=1
  fi

  if [ "$REDO" -eq 0 ] && done_stage --stage final --model "$m" --seed "$SEED"
  then
    echo "=== model $m, seed $SEED: final stage already done, skipped ==="
  else
    echo "=== model $m, seed $SEED: final stage ==="
    uv run python scripts/run_baseline.py model="$m" seed="$SEED" experiment=zones \
      stage=final final_eval=true
    REDO=1
  fi

  if [ "$REDO" -eq 0 ] && done_stage --stage analysis --model "$m" --seed "$SEED"
  then
    echo "=== model $m, seed $SEED: zone analysis and WARN explanation already done, skipped ==="
  else
    echo "=== model $m, seed $SEED: zone analysis ==="
    uv run python scripts/analyze_zones.py --model "$m" --seed "$SEED"

    echo "=== model $m, seed $SEED: WARN explanation ==="
    uv run python scripts/xai_warn.py --model "$m" --seed "$SEED"
    REDO=1
  fi
  RAN_ANY=$((RAN_ANY + REDO))
done

if [ "$RAN_ANY" -eq 0 ] && done_stage --stage tail --models "${MODELS[@]}" --seed "$SEED"
then
  echo "=== seed $SEED: sample explanation and calibration already done, skipped ==="
else
  echo "=== seed $SEED: explanation of the fixed test sample ==="
  uv run python scripts/xai_sample.py --seed "$SEED" --models "${MODELS[@]}"

  echo "=== seed $SEED: calibration ==="
  uv run python scripts/calibrate_scores.py --seed "$SEED"
fi

echo "=== done: seed $SEED, models ${MODELS[*]} ==="
