#!/bin/bash
# WEEK1 CPU-only scoring of ONE run from saved test predictions (same resources as
# things_init_verdict.sbatch, no GPU). Appends one row to results/week1/scores.csv.
#   sbatch --dependency=afterany:<train job> slurm/week1_score.sbatch --variant bs128 --seed 33 --train-job <id>
#   sbatch slurm/week1_score.sbatch --variant SHO-H --seed 33 --expect 0.19875000417232513   # control
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -J nbcpu
#SBATCH -o logs/%x_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
set -eo pipefail
export CUDA_VISIBLE_DEVICES= TMPDIR=$HOME/tmp && mkdir -p "$TMPDIR"
echo "[week1_score] job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is) args: $*"
python results/week1/week1_score.py "$@"
echo "[week1_score] end=$(date -Is)"
