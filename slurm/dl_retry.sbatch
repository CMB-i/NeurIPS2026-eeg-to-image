#!/bin/bash
# `neuralbench … --download` with up to 20 attempts, 5 min apart (OSF throws 502s).
#   sbatch slurm/dl_retry.sbatch eeg image --dataset xu2025alljoined
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH -J dlretry
#SBATCH -o logs/%x_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
which neuralbench || exit 1
[[ -f ~/.things_pwd ]] && export NEURALFETCH_THINGS_PASSWORD="$(cat ~/.things_pwd)"
export TMPDIR=$HOME/tmp && mkdir -p "$TMPDIR"

for i in $(seq 1 20); do
  echo "=== attempt $i ==="
  neuralbench "$@" --download && { echo DOWNLOAD_OK; exit 0; }
  sleep 300
done
exit 1
