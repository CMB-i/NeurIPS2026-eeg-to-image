#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -J text_eval
#SBATCH -o /dgxa_home/se24ucse119/post_deadline/text_run/eval_%j.log
source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
set -eo pipefail
export TMPDIR=$HOME/tmp; mkdir -p "$TMPDIR"
hostname; nvidia-smi -L || true
python ~/post_deadline/text_run/text_eval.py
