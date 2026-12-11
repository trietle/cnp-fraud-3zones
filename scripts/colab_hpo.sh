#!/usr/bin/env bash
# Run one HPO notebook on a Colab T4 with the Colab CLI (https://github.com/googlecolab/google-colab-cli).
#
# It creates a T4 session, mounts Drive, runs every cell of the notebook, saves the session log
# to this machine and stops the session. The notebook does the real work: it clones the repository,
# checks the cache on Drive and calls scripts/run_hpo.py for the six models. The studies and the
# results stay on Drive, under OUT_ROOT of the notebook.
#
# Usage: bash scripts/colab_hpo.sh <ieee-cis|sparkov> [full|smoke]
#   full   (default) the full study of the notebook, SMOKE_TEST = False
#   smoke  2 trials per model and no re-rank, to measure the time per trial, SMOKE_TEST = True
# Example: bash scripts/colab_hpo.sh ieee-cis smoke
#
# Needs: the colab CLI with a working login. The repository is public, so no token is needed.
# GITHUB_TOKEN is optional: set it (read-only token) only to clone a private copy of the repository.
# Options through the environment:
#   KEEP=1       do not stop the session at the end, for example to read the logs or reuse the VM
#   TIMEOUT=sec  time limit of the run in seconds (default 86400). colab exec stops after 30 s
#                without it, so the value must cover the whole study.
#   SESSION=name session name (default hpo-<dataset>)
#   HIGH_MEM=1   request the high-RAM machine shape of the T4 (needs Colab Pro or Pro+)
#   MODELS="a b" models of this run, separated by spaces (default: the MODELS of the notebook).
#                Use it to split the study into several sessions. Keep the same RUN_SUFFIX in
#                the notebook, so every session resumes the same studies.
#
# The notebook file is not changed. SMOKE_TEST and MODELS are set in a temporary copy.

set -euo pipefail
cd "$(dirname "$0")/.."

DATASET="${1:-}"
MODE="${2:-full}"
case "$DATASET" in
  ieee-cis) NOTEBOOK="notebooks/colab_hpo.ipynb" ;;
  sparkov)  NOTEBOOK="notebooks/colab_hpo_sparkov.ipynb" ;;
  *) echo "[ERROR] Usage: bash scripts/colab_hpo.sh <ieee-cis|sparkov> [full|smoke]" >&2; exit 1 ;;
esac
case "$MODE" in
  full)  SMOKE="False" ;;
  smoke) SMOKE="True" ;;
  *) echo "[ERROR] The mode must be full or smoke, not '$MODE'" >&2; exit 1 ;;
esac

command -v colab >/dev/null || { echo "[ERROR] The colab CLI is not installed. Run: uv tool install google-colab-cli" >&2; exit 1; }
[ -f "$NOTEBOOK" ] || { echo "[ERROR] $NOTEBOOK not found" >&2; exit 1; }

SESSION="${SESSION:-hpo-${DATASET}}"
TIMEOUT="${TIMEOUT:-86400}"
KEEP="${KEEP:-0}"
LOG_DIR="fraud_baselines_out_colab_logs"   # ignored by git
LOG="$LOG_DIR/colab_hpo_${DATASET}_${MODE}_$(date +%Y%m%d_%H%M%S).md"
mkdir -p "$LOG_DIR"

# Temporary copy of the notebook with the requested mode.
RUN_NB="$(mktemp --suffix=.ipynb)"
sed -E "s/SMOKE_TEST = (True|False)/SMOKE_TEST = ${SMOKE}/" "$NOTEBOOK" > "$RUN_NB"
if ! grep -q "SMOKE_TEST = ${SMOKE}" "$RUN_NB"
then
  echo "[ERROR] SMOKE_TEST line not found in $NOTEBOOK" >&2; rm -f "$RUN_NB"; exit 1
fi
if [ -n "${MODELS:-}" ]
then
  for m in $MODELS
  do
    case "$m" in
      logreg_embed|lightgbm|xgboost|catboost|mlp|resnet_attn) ;;
      *) echo "[ERROR] Unknown model '$m'" >&2; rm -f "$RUN_NB"; exit 1 ;;
    esac
  done
  # The notebook is JSON, so its quotes are escaped as \" . Two backslashes in the sed replacement give one.
  MODEL_LIST="$(printf '\\\\"%s\\\\", ' $MODELS)"
  sed -i -E "s/MODELS = \[[^]]*\]/MODELS = [${MODEL_LIST%, }]/" "$RUN_NB"
  WANT="$(printf '\\"%s\\", ' $MODELS)"
  grep -qF "MODELS = [${WANT%, }]" "$RUN_NB" || { echo "[ERROR] MODELS line not found in $NOTEBOOK" >&2; rm -f "$RUN_NB"; exit 1; }
fi

SESSION_STARTED=0
finish() {
  status=$?
  rm -f "$RUN_NB"
  if [ "$SESSION_STARTED" -eq 1 ]
  then
    colab log -s "$SESSION" -o "$LOG" || echo "[WARN] Could not save the session log"
    echo "[OK] Session log: $LOG"
    # colab exec --env writes the token as a line of code into the session history. Remove it from
    # the saved log and from the history of the CLI.
    if [ -n "${GITHUB_TOKEN:-}" ]
    then
      for f in "$LOG" "$HOME"/.config/colab-cli/history/*
      do
        [ -f "$f" ] && sed -i -E 's/(github_pat_|ghp_)[A-Za-z0-9_]+/<redacted>/g' "$f"
      done
      echo "[OK] Token removed from the log and the CLI history"
    fi
    if [ "$KEEP" = "1" ]
    then
      echo "[OK] Session $SESSION is still running. Stop it with: colab stop -s $SESSION"
    else
      colab stop -s "$SESSION" || echo "[WARN] Could not stop session $SESSION. Check: colab sessions"
    fi
  fi
  [ "$status" -eq 0 ] && echo "[OK] Done: $DATASET $MODE" || echo "[ERROR] Failed with exit code $status"
  exit "$status"
}
trap finish EXIT

echo "[OK] Notebook: $NOTEBOOK | dataset: $DATASET | mode: $MODE | session: $SESSION | timeout: ${TIMEOUT}s"
MEM_FLAG=()
[ "${HIGH_MEM:-0}" = "1" ] && MEM_FLAG=(--high-mem)
colab new -s "$SESSION" --gpu T4 "${MEM_FLAG[@]}"
SESSION_STARTED=1
colab status -s "$SESSION" || echo "[WARN] Could not read the machine shape"
colab drivemount -s "$SESSION"
# The token is optional. --env puts it in the remote kernel only. It is visible in the process list
# of this machine while the command runs.
ENV_FLAG=()
[ -n "${GITHUB_TOKEN:-}" ] && ENV_FLAG=(--env "GITHUB_TOKEN=${GITHUB_TOKEN}")
colab exec -s "$SESSION" --timeout "$TIMEOUT" "${ENV_FLAG[@]}" -f "$RUN_NB"
