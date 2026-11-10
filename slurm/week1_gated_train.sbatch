#!/bin/bash
# WEEK1-EXT gated training: trains ONLY if SUMMARY.md says "GATE $GATE_TAG PROMISING" and was written
# after $GATE_AFTER; otherwise prints the decision and exits 0 without touching anything. When open, it
# runs slurm/nb.sbatch UNCHANGED with the same arguments and env (NB_SEED, NB_SAVE_PREDS=1).
#   GATE_TAG=wd03 GATE_AFTER=logs/nbcpu_28130.log NB_SEED=35 NB_SAVE_PREDS=1 sbatch --export=ALL \
#       --dependency=afterany:<prev> slurm/week1_gated_train.sbatch eeg image --dataset xu2025alljoined_subjho \
#       -m reve_harness_wd03 --retry
# Same resources as nb.sbatch (whose #SBATCH lines are ignored when it is run with bash).
# NB_SBATCH / WEEK1_DIR may be overridden for offline tests only.
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH -J nb
#SBATCH -o logs/%x_%j.log

source slurm/week1_gate_lib.sh
NB_SBATCH=${NB_SBATCH:-slurm/nb.sbatch}
echo "[week1-gate] job=${SLURM_JOB_ID:-none} $(date -Is) train tag=${GATE_TAG:-<unset>} seed=${NB_SEED:-<unset>} args: $*"
if ! w1_gate_open "${GATE_TAG:-}"; then echo "[week1-gate] DECISION: not PROMISING / not trusted -> not training"; exit 0; fi
if [[ " $* " != *" -m reve_harness_${GATE_TAG} "* ]]; then
  echo "[week1-gate] DECISION: arguments do not select -m reve_harness_${GATE_TAG} -> refusing"; exit 0; fi
if [[ -z "${NB_SEED:-}" || "${NB_SAVE_PREDS:-}" != 1 || -n "${NB_EVAL_ONLY:-}" ]]; then
  echo "[week1-gate] DECISION: needs NB_SEED and NB_SAVE_PREDS=1 (and no NB_EVAL_ONLY) -> refusing"; exit 0; fi
echo "[week1-gate] DECISION: PROMISING -> running $NB_SBATCH $*"
exec bash "$NB_SBATCH" "$@"
