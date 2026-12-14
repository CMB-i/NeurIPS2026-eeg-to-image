#!/bin/bash
# auxc_s36: runs the repo's slurm/nb.sbatch (unmodified, same SBATCH header) as the baseline recipe did.
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH -J auxc_s36
#SBATCH -o /dgxa_home/se24ucse119/aux_concept/logs/%x_%j.log
set -eo pipefail
export TMPDIR=$HOME/tmp NB_SEED=36 NB_SAVE_PREDS=1 NB_AUX_CONCEPT=1 NB_AUX_LAMBDA=0.1
echo "[auxc_s36] job=$SLURM_JOB_ID node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} start=$(date -Is)"
echo "[auxc_s36] env: NB_SEED=$NB_SEED NB_SAVE_PREDS=$NB_SAVE_PREDS NB_EVAL_ONLY=${NB_EVAL_ONLY:-} NB_AUX_CONCEPT=${NB_AUX_CONCEPT:-} NB_AUX_LAMBDA=${NB_AUX_LAMBDA:-}"
nvidia-smi -L | sed "s/^/[auxc_s36] gpu: /" || true
nvidia-smi --query-gpu=name,uuid,mig.mode.current --format=csv,noheader | sed "s/^/[auxc_s36] visible: /" || true
cd ~/neurips2026-eeg-to-image
bash slurm/nb.sbatch eeg image --dataset xu2025alljoined_subjho -m reve_harness_auxc  --retry
source ~/miniconda3/etc/profile.d/conda.sh; conda activate neuralbench
python ~/aux_concept/check_run.py 3778e296 best.ckpt test_predictions
echo "[auxc_s36] end=$(date -Is)"
