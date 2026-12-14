#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -J hubfix
#SBATCH -o /dgxa_home/se24ucse119/smooth_test/hubfix_%j.log
source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
set -eo pipefail
export TMPDIR=$HOME/tmp; mkdir -p "$TMPDIR"
hostname; nvidia-smi -L || true
python ~/smooth_test/hub_fix.py ~/lg_eval/preds ~/smooth_test/bank.npy sealedA_s33_uid/test_predictions sealedA_s34_uid/test_predictions sealedA_s35_uid/test_predictions shoH_s33_matched_uid/test_predictions shoH_s36_9273d9ee
