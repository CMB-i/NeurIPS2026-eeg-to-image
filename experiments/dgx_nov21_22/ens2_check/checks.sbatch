#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -J ens2_check
#SBATCH -o /dgxa_home/se24ucse119/ens2_check/checks_%j.log
# CPU-only. Real harness windows via the equivalence tool's loader path, then Adi's check_ens2.py (unmodified).
source ~/miniconda3/etc/profile.d/conda.sh && conda activate neuralbench
export CUDA_VISIBLE_DEVICES= TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$HOME/tmp OMP_NUM_THREADS=2
echo "node=$(hostname) start=$(date -Is)"
cd ~/ens2_check
python dump_real.py
python check_ens2.py ~/ens2_check/unzipped --x ~/ens2_check/real.npy --batches 20
echo "rc=$? end=$(date -Is)"
