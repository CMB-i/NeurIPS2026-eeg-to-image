#!/bin/bash
# WEEK1 summary: writes results/week1/SUMMARY.md from scores.csv + jobs.tsv. CPU only.
#   sbatch --dependency=afterany:<last scoring job> slurm/week1_summary.sbatch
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
echo "[week1_summary] job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
python results/week1/week1_summary.py
echo "[week1_summary] end=$(date -Is)"
