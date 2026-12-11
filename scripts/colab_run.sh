#!/usr/bin/env bash
# Train final seeds on a Colab T4 with the Colab CLI (https://github.com/googlecolab/google-colab-cli).
#
# It creates a T4 session, mounts Drive, runs every cell of the run notebook, saves the session log
# to this machine and stops the session. The notebook clones the repository, trains the six models
# of each seed and pools the seeds when every seed of POOL_SEEDS is done. The results stay on
# Drive, under OUT_ROOT of the notebook. HPO has its own script, scripts/colab_hpo.sh.
#
# Usage: SEEDS="95" bash scripts/colab_run.sh <ieee-cis|sparkov>
#   ieee-cis  notebooks/colab_run.ipynb
#   sparkov   notebooks/colab_run_sparkov.ipynb
#
# Needs: the colab CLI with a working login. The repository is public, so no token is needed.
# GITHUB_TOKEN is optional: set it (read-only token) only to clone a private copy of the repository.
# Options through the environment:
#   SEEDS="95"   seeds of this session, separated by spaces (required). Use one seed per session.
#   MODELS="a b" models of this run, separated by spaces (default: the MODELS of the notebook)
#   KEEP=1       do not stop the session at the end, for example to read the logs or reuse the VM
#   TIMEOUT=sec  time limit of the run in seconds (default 86400). colab exec stops after 30 s
#                without it, so the value must cover the whole run.
#   SESSION=name session name (default run-<dataset>)
#   HIGH_MEM=1   request the high-RAM machine shape of the T4 (needs Colab Pro or Pro+)
#
# The notebook file is not changed. SEEDS and MODELS are set in a temporary copy.

set -euo pipefail
cd "$(dirname "$0")/.."

DATASET="${1:-}"
case "$DATASET" in
  ieee-cis) NOTEBOOK="notebooks/colab_run.ipynb" ;;
  sparkov)  NOTEBOOK="notebooks/colab_run_sparkov.ipynb" ;;
  *) echo "[ERROR] Usage: SEEDS=\"95\" bash scripts/colab_run.sh <ieee-cis|sparkov>" >&2; exit 1 ;;
esac
: "${SEEDS:?[ERROR] Set SEEDS, for example SEEDS=95}"
for s in $SEEDS
do
  [[ "$s" =~ ^[0-9]+$ ]] || { echo "[ERROR] SEEDS must be integers, not '$s'" >&2; exit 1; }
done
for m in ${MODELS:-}
do
  case "$m" in
    logreg_embed|lightgbm|xgboost|catboost|mlp|resnet_attn) ;;
    *) echo "[ERROR] Unknown model '$m'" >&2; exit 1 ;;
  esac
done

command -v colab >/dev/null || { echo "[ERROR] The colab CLI is not installed. Run: uv tool install google-colab-cli" >&2; exit 1; }
[ -f "$NOTEBOOK" ] || { echo "[ERROR] $NOTEBOOK not found" >&2; exit 1; }

SESSION="${SESSION:-run-${DATASET}}"
TIMEOUT="${TIMEOUT:-86400}"
KEEP="${KEEP:-0}"
LOG_DIR="fraud_baselines_out_colab_logs"   # ignored by git
LOG="$LOG_DIR/colab_run_${DATASET}_seed$(echo $SEEDS | tr ' ' '_')_$(date +%Y%m%d_%H%M%S).md"
mkdir -p "$LOG_DIR"

# Temporary copy of the notebook. SEEDS and MODELS are set in the config cell through the JSON,
# so the quotes of the notebook stay valid. Old outputs are removed, the VM does not need them.
RUN_NB="$(mktemp --suffix=.ipynb)"
python3 - "$NOTEBOOK" "$RUN_NB" "$SEEDS" "${MODELS:-}" <<'EOF' || { rm -f "$RUN_NB"; exit 1; }
import json, re, sys
src, dst, seeds, models = sys.argv[1:]
nb = json.load(open(src))
text = lambda c: "".join(c["source"])


def put(pattern, line):
    hits = [c for c in nb["cells"] if re.search(pattern, text(c), flags=re.M)]
    if len(hits) != 1:
        sys.exit(f"[ERROR] {pattern} found in {len(hits)} cells of {src}")
    hits[0]["source"] = re.sub(pattern, lambda m: line, text(hits[0]), count=1, flags=re.M)


put(r"^SEEDS = \[[^]\n]*\]", f"SEEDS = [{', '.join(seeds.split())}]")
if models:
    put(r"^MODELS = \[[^]\n]*\]", "MODELS = [" + ", ".join(f'"{m}"' for m in models.split()) + "]")
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(dst, "w"), indent=1)
print(f"[OK] {src}: SEEDS = [{', '.join(seeds.split())}], MODELS = {models.split() or 'all'}")
EOF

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
  [ "$status" -eq 0 ] && echo "[OK] Done: $DATASET seeds $SEEDS" || echo "[ERROR] Failed with exit code $status"
  exit "$status"
}
trap finish EXIT

echo "[OK] Notebook: $NOTEBOOK | dataset: $DATASET | seeds: $SEEDS | session: $SESSION | timeout: ${TIMEOUT}s"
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
