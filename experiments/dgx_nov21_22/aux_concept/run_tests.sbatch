#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -J auxc_test
#SBATCH -o /dgxa_home/se24ucse119/aux_concept/test_%j.log
# CPU-only tests of the AUX-CONCEPT patch (no GPU requested, no uid folders created).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate neuralbench; set -o pipefail
export TMPDIR=$HOME/tmp CUDA_VISIBLE_DEVICES=""
unset NB_AUX_CONCEPT NB_AUX_LAMBDA NB_RKD
echo "node=$(hostname) start=$(date -Is)"
cd ~/aux_concept
python provenance_check.py; p=$?
python aux_test.py; t=$?
echo "provenance rc=$p tests rc=$t end=$(date -Is)"
exit $(( p || t ))
