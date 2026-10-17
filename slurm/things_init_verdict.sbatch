#!/bin/bash
# CPU-only THINGS-INIT verdict (same resources as nbcpu.sbatch, no GPU). Scores the four
# THINGS-INIT runs and the SHO-H control one run per invocation (~4.3 GB peak each).
#   sbatch --dependency=afterany:<last GPU job> slurm/things_init_verdict.sbatch \
#       --job s33=<id> --job s34=<id> --job s35=<id> --job s36=<id>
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
echo "[verdict] job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is) args: $*"
python tools/things_init_verdict.py --out results/things_init "$@"
echo "[verdict] end=$(date -Is)"
