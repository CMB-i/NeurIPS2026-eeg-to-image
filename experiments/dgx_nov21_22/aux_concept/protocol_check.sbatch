#!/bin/bash
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -J auxc_proto
#SBATCH -o /dgxa_home/se24ucse119/aux_concept/protocol_check_%j.log
# Read-only: score the saved SHO-H s36 baseline preds with px_eval (full test, all windows).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate neuralbench; set -eo pipefail
export TMPDIR=$HOME/tmp
python ~/lg_eval/local_eval_export/px_eval.py ~/lg_eval/preds s36base=shoH_s36_9273d9ee
