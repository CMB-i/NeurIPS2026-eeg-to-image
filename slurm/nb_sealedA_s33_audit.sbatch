#!/bin/bash
# Audit-only counterpart to nb.sbatch. Submit from the repository root so logs
# are written to logs/nb_sealedA_s33_audit_<jobid>.log.
#
# Example (after separate approval):
#   NB_SEED=33 sbatch --export=ALL --nodelist=dgxa --gres=gpu:a100_3g.20gb:1 \
#     slurm/nb_sealedA_s33_audit.sbatch eeg image -m reve_harness_sealed_a --retry
#
# This wrapper intentionally uses the cloned audit environment and an isolated
# SAVE_DIR configured by NEURALBENCH_CONFIG. It must never use --force.
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH -J sealedA_s33
#SBATCH -o logs/%x_%j.log

set -euo pipefail

PROJECT_ROOT=/dgxa_home/se24ucse099/NeurIPS2026-eeg-to-image
AUDIT_PREFIX="$PROJECT_ROOT/.audit_envs/eeg2img_audit"
AUDIT_CONFIG="$PROJECT_ROOT/configs/neuralbench_config.sealedA_s33.audit.json"
AUDIT_SAVE_DIR="$PROJECT_ROOT/audit_runs/sealedA_s33"

# Keep relative output paths (including Slurm logs) anchored at the project.
cd "$PROJECT_ROOT"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$AUDIT_PREFIX"

[[ "${CONDA_PREFIX:-}" == "$AUDIT_PREFIX" ]] || {
  echo "[sealedA_s33_audit] wrong CONDA_PREFIX: ${CONDA_PREFIX:-unset}" >&2; exit 1;
}
export NEURALBENCH_CONFIG="$AUDIT_CONFIG"

NB_EXE=$(command -v neuralbench || true)
[[ "$NB_EXE" == "$AUDIT_PREFIX/bin/neuralbench" ]] || {
  echo "[sealedA_s33_audit] neuralbench executable is not from audit prefix: ${NB_EXE:-not found}" >&2; exit 1;
}

NB_PKG=$(python - "$AUDIT_PREFIX" "$AUDIT_CONFIG" "$AUDIT_SAVE_DIR" <<'PY'
import importlib.metadata as md
import json
import sys
from pathlib import Path
import neuralbench

prefix = Path(sys.argv[1]).resolve()
config_path = Path(sys.argv[2])
save_dir = sys.argv[3]
module_path = Path(neuralbench.__file__).resolve()
if Path(sys.prefix).resolve() != prefix:
    raise SystemExit(f"[sealedA_s33_audit] wrong Python prefix: {sys.prefix}")
if not module_path.is_relative_to(prefix):
    raise SystemExit(f"[sealedA_s33_audit] NeuralBench imported outside audit prefix: {module_path}")
if md.version("neuralbench") != "0.3.1":
    raise SystemExit(f"[sealedA_s33_audit] expected NeuralBench 0.3.1, got {md.version('neuralbench')}")
if not config_path.is_file():
    raise SystemExit(f"[sealedA_s33_audit] missing config: {config_path}")
config = json.loads(config_path.read_text())
if config.get("SAVE_DIR") != save_dir:
    raise SystemExit(f"[sealedA_s33_audit] unexpected SAVE_DIR: {config.get('SAVE_DIR')!r}")
if not (prefix / "lib/python3.12/site-packages/neuralbench/models/reve_harness_sealed_a.yaml").is_file():
    raise SystemExit("[sealedA_s33_audit] missing installed reve_harness_sealed_a.yaml")
if not (prefix / "lib/python3.12/site-packages/neuralbench/tasks/eeg/image/datasets/xu2025alljoined.yaml").is_file():
    raise SystemExit("[sealedA_s33_audit] missing installed SEALED-A dataset YAML")
print(module_path.parent)
PY
)
GRID="$NB_PKG/defaults/grid.yaml"
CFG="$NB_PKG/defaults/config.yaml"

# The first approved run must start from a fresh output root; a populated root
# could make --retry return cached results. Fail before touching any registries.
if [[ -e "$AUDIT_SAVE_DIR" ]]; then
  if [[ ! -d "$AUDIT_SAVE_DIR" ]] || [[ -n "$(find "$AUDIT_SAVE_DIR" -mindepth 1 -print -quit)" ]]; then
    echo "[sealedA_s33_audit] audit SAVE_DIR is not an empty fresh directory; refusing possible cache reuse: $AUDIT_SAVE_DIR" >&2
    exit 1
  fi
  echo "[sealedA_s33_audit] audit SAVE_DIR exists but is empty; fresh output root confirmed: $AUDIT_SAVE_DIR"
fi
# No stale in-flight cleanup is needed for an absent audit root. In particular,
# this wrapper never clears registries under the shared CACHE_DIR or original SAVE_DIR.

# Restore backups left by earlier audit jobs, never from the original package.
for f in "$GRID" "$CFG"; do
  for b in "$f".job[0-9]*; do
    [[ -e "$b" ]] || continue
    old=${b##*.job}
    if ! running=$(squeue -h -j "$old" -t RUNNING 2>&1); then
      echo "[sealedA_s33_audit] cannot establish whether job $old is running; refusing restore: $running" >&2
      exit 1
    fi
    if [[ -n "$running" ]]; then
      echo "[sealedA_s33_audit] $b belongs to running job $old" >&2; exit 1
    fi
    mv -f "$b" "$f"
    echo "[sealedA_s33_audit] restored $f from stale backup of job $old"
  done
done

if [[ "${NB_EVAL_ONLY:-}" != "1" ]] && grep -q "^eval_only:" "$CFG"; then
  echo "[sealedA_s33_audit] eval_only found in $CFG but NB_EVAL_ONLY is not set; refusing to run" >&2; exit 1
fi
if [[ "${NB_SAVE_PREDS:-}" != "1" ]] && grep -q "^save_test_predictions:" "$CFG"; then
  echo "[sealedA_s33_audit] save_test_predictions found in $CFG but NB_SAVE_PREDS is not set; refusing to run" >&2; exit 1
fi

RESTORE=()
trap 'for f in "${RESTORE[@]}"; do mv -f "$f.job$SLURM_JOB_ID" "$f"; done
      echo "[sealedA_s33_audit] post-run config check: $(grep -cE "^(eval_only|save_test_predictions):" "$CFG") eval_only/save_test_predictions line(s) in $CFG (0 expected unless another job edited it)"' EXIT

# Restrict the seed grid to one seed, backing up/restoring only the audit clone.
if [[ -n "${NB_SEED:-}" ]]; then
  cp "$GRID" "$GRID.job$SLURM_JOB_ID"
  RESTORE+=("$GRID")
  python - "$GRID" "$NB_SEED" <<'PY'
import re
import sys

path, seed = sys.argv[1], sys.argv[2]
text = open(path).read()
new, count = re.subn(
    r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+",
    f"seed:\n  - {seed}\n",
    text,
    flags=re.M,
)
if count != 1:
    raise SystemExit(f"[sealedA_s33_audit] could not find the seed list in {path}")
open(path, "w").write(new)
print(f"[sealedA_s33_audit] NeuralBench grid restricted to seed {seed}")
PY
fi

# Optional test-only behavior retained from nb.sbatch; edits stay in the clone.
if [[ "${NB_EVAL_ONLY:-}" == "1" ]]; then
  grep -q "^eval_only:" "$CFG" && { echo "[sealedA_s33_audit] eval_only already in $CFG"; exit 1; }
  cp "$CFG" "$CFG.job$SLURM_JOB_ID"
  RESTORE+=("$CFG")
  sed -i 's/^seed: \(.*\)$/seed: \1\neval_only: true/' "$CFG"
  grep -q "^eval_only: true$" "$CFG" || { echo "[sealedA_s33_audit] failed to set eval_only"; exit 1; }
  echo "[sealedA_s33_audit] eval_only: true (restored on exit)"
fi

if [[ "${NB_SAVE_PREDS:-}" == "1" ]]; then
  grep -q "^save_test_predictions:" "$CFG" && { echo "[sealedA_s33_audit] save_test_predictions already in $CFG"; exit 1; }
  if [[ ! -e "$CFG.job$SLURM_JOB_ID" ]]; then
    cp "$CFG" "$CFG.job$SLURM_JOB_ID"
    RESTORE+=("$CFG")
  fi
  sed -i 's/^seed: \(.*\)$/seed: \1\nsave_test_predictions: true/' "$CFG"
  grep -q "^save_test_predictions: true$" "$CFG" || { echo "[sealedA_s33_audit] failed to set save_test_predictions"; exit 1; }
  echo "[sealedA_s33_audit] save_test_predictions: true (restored on exit)"
fi

echo "[sealedA_s33_audit] job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
echo "[sealedA_s33_audit] NeuralBench $*"
neuralbench "$@"
echo "[sealedA_s33_audit] end=$(date -Is)"
