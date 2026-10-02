#!/bin/bash
# Record our NeuralBench edits + environment into the repo (run on the DGX from the repo root).
# Needed for the reproducibility audit: the patched site-packages files are not in git otherwise.
set -e
source ~/miniconda3/etc/profile.d/conda.sh && conda activate neuralbench
NB=$(python -c "import neuralbench, os; print(os.path.dirname(neuralbench.__file__))")
mkdir -p patches
for f in defaults/config.yaml tasks/eeg/image/config.yaml tasks/eeg/image/datasets/xu2024alljoined.yaml main.py; do
  for orig in "$NB/$f.bak" "$NB/$f.pre-maxjobs" "$NB/$f.pre-eeg-resource-fix"; do :; done
  out="patches/$(echo "$f" | tr / _).diff"
  base=$(ls -1 "$NB/$f".bak "$NB/$f".pre-* 2>/dev/null | head -1 || true)
  [[ "$f" == main.py && -f ~/main.py.pre-ckpt ]] && base=~/main.py.pre-ckpt
  if [[ -n "$base" ]]; then diff -u "$base" "$NB/$f" > "$out" || true; echo "patch  $out"; fi
  cp "$NB/$f" "patches/current_$(echo "$f" | tr / _)"
done
pip freeze > patches/pip-freeze.txt
conda env export --no-builds > patches/env.yml
python -c "import json,os; c=json.load(open(os.path.expanduser('~/.neuralbench/config.json'))); print(json.dumps(c, indent=2))" > patches/neuralbench_config.json
echo "done → patches/"
