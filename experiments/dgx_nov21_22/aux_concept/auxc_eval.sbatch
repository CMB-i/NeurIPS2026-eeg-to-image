#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -J auxc_eval
#SBATCH -o /dgxa_home/se24ucse119/aux_concept/auxc_eval_%j.log
source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
set -eo pipefail
export TMPDIR=$HOME/tmp; mkdir -p "$TMPDIR"
hostname; nvidia-smi -L || true
python ~/aux_concept/auxc_eval.py
