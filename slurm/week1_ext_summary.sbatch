#!/bin/bash
# WEEK1-EXT summary (CPU): writes results/week1/SUMMARY_EXT.md. Always runs (also when no gate opened).
#   GATE_AFTER=logs/nbcpu_28130.log sbatch --export=ALL --dependency=afterany:<gated score> slurm/week1_ext_summary.sbatch
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -J nbcpu
#SBATCH -o logs/%x_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
set -eo pipefail
export CUDA_VISIBLE_DEVICES=
echo "[week1_ext_summary] job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is) GATE_AFTER=${GATE_AFTER:-<unset>}"
python results/week1/week1_ext_summary.py
echo "[week1_ext_summary] end=$(date -Is)"
