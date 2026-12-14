#!/bin/bash
# base_s34_eval: runs the repo's slurm/nb.sbatch (unmodified, same SBATCH header) as the baseline recipe did.
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH -J base_s34_eval
#SBATCH -o /dgxa_home/se24ucse119/aux_concept/logs/%x_%j.log
set -eo pipefail
export TMPDIR=$HOME/tmp NB_SEED=34 NB_SAVE_PREDS=1 NB_EVAL_ONLY=1
echo "[base_s34_eval] job=$SLURM_JOB_ID node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} start=$(date -Is)"
echo "[base_s34_eval] env: NB_SEED=$NB_SEED NB_SAVE_PREDS=$NB_SAVE_PREDS NB_EVAL_ONLY=${NB_EVAL_ONLY:-} NB_AUX_CONCEPT=${NB_AUX_CONCEPT:-} NB_AUX_LAMBDA=${NB_AUX_LAMBDA:-}"
nvidia-smi -L | sed "s/^/[base_s34_eval] gpu: /" || true
nvidia-smi --query-gpu=name,uuid,mig.mode.current --format=csv,noheader | sed "s/^/[base_s34_eval] visible: /" || true
cd ~/neurips2026-eeg-to-image
bash slurm/nb.sbatch eeg image --dataset xu2025alljoined_subjho -m reve_harness -c /dgxa_home/se24ucse119/adi_sub/shoH_s34_best_load.pt --retry
source ~/miniconda3/etc/profile.d/conda.sh; conda activate neuralbench
python ~/aux_concept/check_run.py 92d453f4 test_predictions
echo "[base_s34_eval] end=$(date -Is)"
