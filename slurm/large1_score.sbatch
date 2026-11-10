#!/bin/bash
# WEEK1-LARGE CPU scoring: scores the reve_harness_large s33 run with results/week1/week1_score.py (unchanged;
# WEEK1_OUT=results/large1 -> results/large1/{runs.tsv,scores.csv,csv/}), then writes results/large1/VERDICT.md.
#   sbatch --dependency=afterany:<large train job> slurm/large1_score.sbatch <large train job id>
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -J nbcpu
#SBATCH -o logs/%x_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
export CUDA_VISIBLE_DEVICES= TMPDIR=$HOME/tmp && mkdir -p "$TMPDIR"
echo "[large1_score] job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is) train job: $1"
WEEK1_OUT=results/large1 python results/week1/week1_score.py --variant LARGE --seed 33 --train-job "$1" || echo "[large1_score] scorer failed rc=$?"
python results/large1/large_verdict.py
echo "[large1_score] end=$(date -Is)"
