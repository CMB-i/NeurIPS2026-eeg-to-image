#!/bin/bash
# Run any `neuralbench` command as ONE self-contained Slurm job.
#
#   sbatch slurm/nb.sbatch eeg image --dataset xu2025alljoined -m reve --debug
#   NB_SEED=34 sbatch --export=ALL slurm/nb.sbatch eeg image -m reve   # single seed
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

# --- 2. optional: restrict the seed grid to one seed (one seed per process avoids RAM build-up)
if [[ -n "${NB_SEED:-}" ]]; then
  cp "$GRID" "$GRID.job$SLURM_JOB_ID"
  trap 'mv -f "$GRID.job$SLURM_JOB_ID" "$GRID"' EXIT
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

echo "[nb.sbatch] job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
echo "[nb.sbatch] neuralbench $*"
neuralbench "$@"
echo "[nb.sbatch] end=$(date -Is)"
