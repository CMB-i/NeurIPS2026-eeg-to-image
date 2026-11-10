#!/bin/bash
# WEEK1-EXT gated scoring (CPU): for each <tag>:<seed>=<train job>, scores the run with
# results/week1/week1_score.py (appends a row to scores.csv) ONLY if the same gate as the training job
# is open for that tag; otherwise prints the decision. Always exits 0.
#   GATE_AFTER=logs/nbcpu_28130.log sbatch --export=ALL --dependency=afterany:<last gated train> \
#       slurm/week1_gated_score.sbatch wd03:35=<id> wd03:36=<id> bs128:35=<id> ...
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -J nbcpu
#SBATCH -o logs/%x_%j.log

source slurm/week1_gate_lib.sh
if [[ -z "${W1_SCORE_CMD:-}" ]]; then
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate neuralbench
  export CUDA_VISIBLE_DEVICES= TMPDIR=$HOME/tmp && mkdir -p "$TMPDIR"
  W1_SCORE_CMD="python results/week1/week1_score.py"
fi
echo "[week1-gate] job=${SLURM_JOB_ID:-none} $(date -Is) gated scoring: $*"
for spec in "$@"; do
  tag=${spec%%:*}; rest=${spec#*:}; seed=${rest%%=*}; job=${rest#*=}
  if w1_gate_open "$tag"; then
    echo "[week1-gate] DECISION $tag s$seed: PROMISING -> scoring (train job $job)"
    $W1_SCORE_CMD --variant "$tag" --seed "$seed" --train-job "$job" || echo "[week1-gate] scoring $tag s$seed failed (rc $?)"
  else
    echo "[week1-gate] DECISION $tag s$seed: gate closed -> not scored"
  fi
done
echo "[week1-gate] end=$(date -Is)"
exit 0
