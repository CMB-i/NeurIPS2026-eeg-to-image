#!/bin/bash
# KEEP-gated nb.sbatch: trains ONLY if results/things_init/VERDICT.txt starts with "VERDICT: KEEP"
# and was written after $GATE_AFTER (the last THINGS-INIT GPU log), otherwise exits 0 without
# touching anything. Then runs slurm/nb.sbatch unchanged with the same arguments and env.
#   GATE_AFTER=logs/nb_<last GPU job>.log NB_SEED=33 sbatch --export=ALL --dependency=afterany:<verdict job> \
#       slurm/sealed_things.sbatch eeg image -m reve_harness_sealed_a -c ~/adi_sub/things_best_load.pt --retry
# Same resources as nb.sbatch (the #SBATCH lines of nb.sbatch are ignored when it is run with bash).
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH -J nb
#SBATCH -o logs/%x_%j.log

V=results/things_init/VERDICT.txt
first=$(head -n 1 "$V" 2>/dev/null || true)
echo "[sealed-gate] job=${SLURM_JOB_ID:-none} $(date -Is) verdict: ${first:-<no $V>}"
if [[ "$first" != "VERDICT: KEEP"* ]]; then
  echo "[sealed-gate] verdict is not KEEP: not training"; exit 0
fi
if [[ -z "${GATE_AFTER:-}" || ! -e "$GATE_AFTER" || ! "$V" -nt "$GATE_AFTER" ]]; then
  echo "[sealed-gate] $V is not newer than GATE_AFTER=${GATE_AFTER:-<unset>}: stale verdict, not training"; exit 0
fi
echo "[sealed-gate] KEEP: running slurm/nb.sbatch $*"
exec bash slurm/nb.sbatch "$@"
