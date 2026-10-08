#!/bin/bash
# Run any `neuralbench` command as ONE self-contained Slurm job.
#
#   sbatch slurm/nb.sbatch eeg image --dataset xu2025alljoined -m reve --debug
#   NB_SEED=34 sbatch --export=ALL slurm/nb.sbatch eeg image -m reve   # single seed
#   NB_EVAL_ONLY=1 NB_SEED=33 sbatch --export=ALL slurm/nb.sbatch eeg image -m reve -c CKPT --force
#     # test only: sets eval_only: true in defaults/config.yaml for this job, restored on exit
#   NB_SAVE_PREDS=1 ...   # also set save_test_predictions: true (raw test preds -> <uid>/test_predictions)
#
# Requires "CLUSTER": null in ~/.neuralbench/config.json so NeuralBench never
# submits nested jobs (they deadlock on our 2 CPU / 16 GB / 1 GPU quota).
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH -J nb
#SBATCH -o logs/%x_%j.log

# Submit from the repo root: logs go to ./logs/<name>_<jobid>.log
source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
set -eo pipefail
which neuralbench >/dev/null || { echo "neuralbench not on PATH"; exit 1; }

NB_PKG=$(python -c "import neuralbench, os; print(os.path.dirname(neuralbench.__file__))")
GRID="$NB_PKG/defaults/grid.yaml"

# --- 1. clear stale claims left by killed runs (only one of our jobs runs at a time)
python - <<'PY'
import sqlite3, pathlib
root = pathlib.Path.home() / "neuralbench_storage"
n = 0
for sub in ("cache", "save"):
    for p in (root / sub).rglob("inflight.db"):
        c = sqlite3.connect(p); n += c.execute("DELETE FROM inflight").rowcount; c.commit(); c.close()
print(f"[nb.sbatch] cleared {n} stale inflight rows")
PY

# Files copied to <file>.job<id> before editing; moved back on exit.
# The EXIT trap runs on normal exit, errors and SIGTERM (scancel / time limit), but NOT on
# SIGKILL, so first restore backups left behind by earlier jobs that are no longer running.
CFG="$NB_PKG/defaults/config.yaml"
for f in "$GRID" "$CFG"; do
  for b in "$f".job[0-9]*; do
    [[ -e "$b" ]] || continue
    old=${b##*.job}
    if squeue -h -j "$old" -t RUNNING 2>/dev/null | grep -q .; then
      echo "[nb.sbatch] $b belongs to running job $old"; exit 1
    fi
    mv -f "$b" "$f"; echo "[nb.sbatch] restored $f from stale backup of job $old"
  done
done
if [[ "${NB_EVAL_ONLY:-}" != "1" ]] && grep -q "^eval_only:" "$CFG"; then
  echo "[nb.sbatch] eval_only found in $CFG but NB_EVAL_ONLY is not set; refusing to run"; exit 1
fi
if [[ "${NB_SAVE_PREDS:-}" != "1" ]] && grep -q "^save_test_predictions:" "$CFG"; then
  echo "[nb.sbatch] save_test_predictions found in $CFG but NB_SAVE_PREDS is not set; refusing to run"; exit 1
fi
RESTORE=()
trap 'for f in "${RESTORE[@]}"; do mv -f "$f.job$SLURM_JOB_ID" "$f"; done
      echo "[nb.sbatch] post-run config check: $(grep -cE "^(eval_only|save_test_predictions):" "$CFG") eval_only/save_test_predictions line(s) in $CFG (0 expected unless another job edited it)"' EXIT

# --- 2. optional: restrict the seed grid to one seed (one seed per process avoids RAM build-up)
if [[ -n "${NB_SEED:-}" ]]; then
  cp "$GRID" "$GRID.job$SLURM_JOB_ID"
  RESTORE+=("$GRID")
  python - "$GRID" "$NB_SEED" <<'PY'
import re, sys
path, seed = sys.argv[1], sys.argv[2]
txt = open(path).read()
new, n = re.subn(r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+", f"seed:\n  - {seed}\n", txt, flags=re.M)
if n != 1:
    sys.exit(f"[nb.sbatch] could not find the seed list in {path}")
open(path, "w").write(new)
print(f"[nb.sbatch] NeuralBench grid restricted to seed {seed}")
PY
fi

# --- 3. optional: test only (skip fit; evaluate the weights loaded with -c)
if [[ "${NB_EVAL_ONLY:-}" == "1" ]]; then
  # CFG set above
  grep -q "^eval_only:" "$CFG" && { echo "[nb.sbatch] eval_only already in $CFG"; exit 1; }
  cp "$CFG" "$CFG.job$SLURM_JOB_ID"
  RESTORE+=("$CFG")
  sed -i 's/^seed: \(.*\)$/seed: \1\neval_only: true/' "$CFG"
  grep -q "^eval_only: true$" "$CFG" || { echo "[nb.sbatch] failed to set eval_only"; exit 1; }
  echo "[nb.sbatch] eval_only: true (restored on exit)"
fi

# --- 4. optional: save raw per-window test predictions (WindowPredictionCollector)
if [[ "${NB_SAVE_PREDS:-}" == "1" ]]; then
  grep -q "^save_test_predictions:" "$CFG" && { echo "[nb.sbatch] save_test_predictions already in $CFG"; exit 1; }
  # back up only once: NB_EVAL_ONLY may already hold the pristine copy
  if [[ ! -e "$CFG.job$SLURM_JOB_ID" ]]; then
    cp "$CFG" "$CFG.job$SLURM_JOB_ID"
    RESTORE+=("$CFG")
  fi
  sed -i 's/^seed: \(.*\)$/seed: \1\nsave_test_predictions: true/' "$CFG"
  grep -q "^save_test_predictions: true$" "$CFG" || { echo "[nb.sbatch] failed to set save_test_predictions"; exit 1; }
  echo "[nb.sbatch] save_test_predictions: true (restored on exit)"
fi

echo "[nb.sbatch] job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
echo "[nb.sbatch] neuralbench $*"
neuralbench "$@"
echo "[nb.sbatch] end=$(date -Is)"
