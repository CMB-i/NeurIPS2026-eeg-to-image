#!/bin/bash
# WEEK1-EXT gated sealed retrain candidate: reads "BEST <tag>" from a fresh SUMMARY.md (newer than
# $GATE_AFTER). If BEST is wd03|bs128|bs256 and models/reve_harness_sealed_<tag>.yaml exists (and equals
# its patches/ copy), runs slurm/nb.sbatch UNCHANGED as SEALED-A-s33 was run:
#   NB_SEED=33, no NB_SAVE_PREDS, no --dataset:  eeg image -m reve_harness_sealed_<tag> --retry
# Otherwise prints the decision and exits 0. Takes no arguments.
#   GATE_AFTER=logs/nbcpu_28130.log sbatch --export=ALL --dependency=afterany:<ext summary> slurm/week1_gated_sealed.sbatch
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH -J nb
#SBATCH -o logs/%x_%j.log

source slurm/week1_gate_lib.sh
NB_SBATCH=${NB_SBATCH:-slurm/nb.sbatch}
MODELS_DIR=${MODELS_DIR:-$HOME/miniconda3/envs/neuralbench/lib/python3.12/site-packages/neuralbench/models}
PATCHES_DIR=${PATCHES_DIR:-patches}
echo "[week1-gate] job=${SLURM_JOB_ID:-none} $(date -Is) sealed candidate"
if ! tag=$(w1_best); then echo "[week1-gate] DECISION: no BEST variant / summary not trusted -> not training"; exit 0; fi
if ! w1_gate_open "$tag"; then
  echo "[week1-gate] DECISION: BEST $tag but its GATE line is not a single 'GATE $tag PROMISING' -> refusing"; exit 0; fi
Y=$MODELS_DIR/reve_harness_sealed_$tag.yaml
if [[ ! -f "$Y" ]]; then echo "[week1-gate] DECISION: $Y missing -> refusing"; exit 0; fi
if ! cmp -s "$Y" "$PATCHES_DIR/reve_harness_sealed_$tag.yaml"; then
  echo "[week1-gate] DECISION: $Y differs from $PATCHES_DIR copy -> refusing"; exit 0; fi
export NB_SEED=33
unset NB_SAVE_PREDS NB_EVAL_ONLY
echo "[week1-gate] DECISION: BEST $tag -> running $NB_SBATCH eeg image -m reve_harness_sealed_$tag --retry (NB_SEED=33)"
exec bash "$NB_SBATCH" eeg image -m "reve_harness_sealed_$tag" --retry
