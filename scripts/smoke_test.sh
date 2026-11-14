#!/usr/bin/env bash
# Smoke test of the pooling step on finished laptop results. No model is trained.
# It runs every script that pools seeds, with a small bootstrap, for IEEE-CIS and then Sparkov.
#
#   bash scripts/smoke_test.sh
#   SUFFIX=laptop6 bash scripts/smoke_test.sh        other results folder
#   SEEDS="95 96" bash scripts/smoke_test.sh         only some seeds
#   N_BOOT=1000 bash scripts/smoke_test.sh           full bootstrap
#
# Reads: ./fraud_baselines_out_<SUFFIX>/ and ./sparkov_out_<SUFFIX>/
# Writes: tier1_multiseed/ inside each of the two folders.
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

SUFFIX="${SUFFIX:-laptop5}"
SEEDS="${SEEDS:-95 96 97 98 99}"
N_BOOT="${N_BOOT:-200}"
export RUN_SUFFIX="$SUFFIX"

pool()
{
  # The first argument is the list of scripts to run.
  for s in "$@"
  do
    echo "--- $s"
    uv run python "scripts/$s.py" --seeds $SEEDS --n-boot "$N_BOOT"
  done
}

echo "=== ruff ==="
uv run ruff check .

echo "=== IEEE-CIS | suffix $SUFFIX | seeds $SEEDS | n_boot $N_BOOT ==="
(unset FRAUD_DATASET OUT_ROOT
 pool aggregate_seeds review_budget_seeds eval_card_groups rank_agreement \
      model_selection card_precision ensemble_vote fixed_warn_threshold segmented_warn one_warn_per_card)

# Spearman and model selection by new cards are IEEE-CIS only.
echo "=== Sparkov | suffix $SUFFIX | seeds $SEEDS | n_boot $N_BOOT ==="
(export FRAUD_DATASET=sparkov OUT_ROOT=./sparkov_out
 pool aggregate_seeds review_budget_seeds eval_card_groups card_precision \
      fixed_warn_threshold segmented_warn one_warn_per_card)

echo "[OK] Done. See tier1_multiseed/ in fraud_baselines_out_${SUFFIX}/ and sparkov_out_${SUFFIX}/"
