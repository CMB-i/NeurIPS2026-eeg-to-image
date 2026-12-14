#!/bin/bash
# P1 bank loss: runs the repo's slurm/nb.sbatch (unmodified) on reve_harness_sealed_a_bank, seed 33, NB_BANK=1.
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH -J bank_s33
#SBATCH -o /dgxa_home/se24ucse119/bank_test/bank_s33_%j.log
set -eo pipefail
export TMPDIR=$HOME/tmp NB_SEED=33 NB_SAVE_PREDS=1 NB_BANK=1
echo "[bank] job=$SLURM_JOB_ID node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} start=$(date -Is)"
nvidia-smi -L | grep -i mig | sed "s/^/[bank] /" || true
cd ~/neurips2026-eeg-to-image
bash slurm/nb.sbatch eeg image -m reve_harness_sealed_a_bank --retry
source ~/miniconda3/etc/profile.d/conda.sh; conda activate neuralbench
python ~/aux_concept/check_run.py 0254424a best.ckpt test_predictions
echo "[bank] end=$(date -Is)"
