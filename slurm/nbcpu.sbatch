#!/bin/bash
# CPU-only NeuralBench job (downloads, small utilities). Keeps the GPU free.
#   sbatch slurm/nbcpu.sbatch eeg image --dataset xu2025alljoined --download
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
#SBATCH -J nbcpu
#SBATCH -o logs/%x_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
set -eo pipefail
[[ -f ~/.things_pwd ]] && export NEURALFETCH_THINGS_PASSWORD="$(cat ~/.things_pwd)"
export TMPDIR=$HOME/tmp && mkdir -p "$TMPDIR"     # node /tmp is shared and crowded
echo "[nbcpu] neuralbench $*"
neuralbench "$@"
