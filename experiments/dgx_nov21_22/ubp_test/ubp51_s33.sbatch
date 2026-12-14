#!/bin/bash
# UBP-1 k51: runs the repo's slurm/nb.sbatch (unmodified, same SBATCH header) on reve_harness_sealed_a_ubp51, seed 33.
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH -J ubp51_s33
#SBATCH -o /dgxa_home/se24ucse119/ubp_test/ubp51_s33_%j.log
set -eo pipefail
export TMPDIR=$HOME/tmp NB_SEED=33 NB_SAVE_PREDS=1
echo "[ubp51] job=$SLURM_JOB_ID node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} start=$(date -Is)"
nvidia-smi -L | grep -i mig | sed "s/^/[ubp51] /" || true
cd ~/neurips2026-eeg-to-image
bash slurm/nb.sbatch eeg image -m reve_harness_sealed_a_ubp51 --retry
source ~/miniconda3/etc/profile.d/conda.sh; conda activate neuralbench
python ~/aux_concept/check_run.py c0ac2c2a best.ckpt test_predictions
echo "[ubp51] end=$(date -Is)"
