#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH -J ubp_prof
#SBATCH -o /dgxa_home/se24ucse119/ubp_test/prof_%j.log
source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
set -eo pipefail
export TMPDIR=$HOME/tmp; mkdir -p "$TMPDIR"
hostname; nvidia-smi -L || true
echo "node=$(hostname) start=$(date -Is)"; python ~/ubp_test/profile_feat.py; echo "end=$(date -Is)"
