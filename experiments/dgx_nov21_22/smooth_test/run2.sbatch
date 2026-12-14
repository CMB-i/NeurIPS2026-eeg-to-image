#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH -J smooth2
#SBATCH -o /dgxa_home/se24ucse119/smooth_test/out2_%j.log
source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
set -eo pipefail
export TMPDIR=$HOME/tmp; mkdir -p "$TMPDIR"
hostname; nvidia-smi -L || true
run() { python ~/smooth_test/smooth_eval2.py ~/lg_eval/preds ~/smooth_test/bank.npy ~/smooth_test/bank_keys.txt \
  sealedA_s33_uid/test_predictions sealedA_s34_uid/test_predictions sealedA_s35_uid/test_predictions; }
# one retry with a smaller chunk on CUDA OOM
if ! run 2> >(tee $HOME/smooth_test/err2_$SLURM_JOB_ID.txt >&2); then
  grep -q "OutOfMemoryError\|CUDA out of memory" $HOME/smooth_test/err2_$SLURM_JOB_ID.txt && { echo "OOM -> CHUNK=256"; CHUNK=256 run; } || exit 1
fi
