#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -J text_test
#SBATCH -o /dgxa_home/se24ucse119/post_deadline/text_run/test_%j.log
# CPU-only tests of the TEXT-1 patch + lambda calibration (no GPU, no uid folders).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate neuralbench; set -o pipefail
export TMPDIR=$HOME/tmp CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset NB_TEXT NB_TEXT_EMB NB_AUX_CONCEPT NB_RKD NB_BANK
echo "node=$(hostname) start=$(date -Is)"
cd ~/post_deadline/text_run
python text_test.py; t=$?
echo "tests rc=$t end=$(date -Is)"; exit $t
