#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -J equiv_s34v3
#SBATCH -o /dgxa_home/se24ucse119/bank_test/pkg_dryrun/equiv_%j.log
# CPU-only: NeuralBench model (sealedA_s34_load.pt) vs the Solver in the UNZIPPED dry-run package.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate neuralbench
export CUDA_VISIBLE_DEVICES= TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$HOME/tmp
unset NB_BANK NB_AUX_CONCEPT NB_RKD
echo "node=$(hostname) start=$(date -Is)"
cd ~/neurips2026-eeg-to-image
python tools/solver_equivalence.py --ckpt ~/bank_test/pkg_dryrun/sealedA_s34_load.pt \
  --submission-dir ~/bank_test/pkg_dryrun/unzipped
echo "rc=$? end=$(date -Is)"
