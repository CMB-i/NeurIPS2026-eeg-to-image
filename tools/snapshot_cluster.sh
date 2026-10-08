#!/bin/bash
# Record our NeuralBench/NeuralFetch edits + environment into the repo (run on the DGX from the repo root).
# Needed for the reproducibility audit: the patched site-packages files are not in git otherwise.
#
# For each patched file: patches/current_<path>  (full copy of what is installed now)
#                        patches/<path>.diff      (diff against the EARLIEST backup we kept; this is
#                                                  the closest thing we have to stock 0.3.1, not a
#                                                  verified upstream copy)
set -e
source ~/miniconda3/etc/profile.d/conda.sh && conda activate neuralbench
SP=$(python -c "import neuralbench, os; print(os.path.dirname(os.path.dirname(neuralbench.__file__)))")
mkdir -p patches

# path under site-packages | baseline (relative to site-packages, absolute, or "-" for a new file)
FILES=(
  "neuralbench/callbacks.py|neuralbench/callbacks.py.bak"
  "neuralbench/model_factory.py|neuralbench/model_factory.py.bak"
  "neuralbench/main.py|$HOME/main.py.pre-ckpt"
  "neuralbench/defaults/config.yaml|neuralbench/defaults/config.yaml.bak"
  "neuralbench/tasks/eeg/image/config.yaml|neuralbench/tasks/eeg/image/config.yaml.pre-maxjobs"
  "neuralbench/tasks/eeg/image/datasets/xu2024alljoined.yaml|neuralbench/tasks/eeg/image/datasets/xu2024alljoined.yaml.bak"
  "neuralbench/tasks/eeg/image/datasets/xu2025alljoined.yaml|neuralbench/tasks/eeg/image/datasets/xu2025alljoined.yaml.bak"
  "neuralbench/tasks/eeg/image/datasets/xu2025alljoined_subjho.yaml|neuralbench/tasks/eeg/image/datasets/xu2025alljoined.yaml"
  "neuralfetch/studies/xu2025alljoined.py|neuralfetch/studies/xu2025alljoined.py.bak"
)

for entry in "${FILES[@]}"; do
  f=${entry%%|*}; base=${entry#*|}
  [[ "$base" == /* ]] || base="$SP/$base"
  name=$(echo "$f" | tr / _)
  if [[ ! -f "$SP/$f" ]]; then echo "MISSING $SP/$f"; continue; fi
  cp "$SP/$f" "patches/current_$name"
  if [[ -f "$base" ]]; then
    diff -u "$base" "$SP/$f" > "patches/$name.diff" || true
    echo "patch  patches/$name.diff  (base: ${base#$SP/})"
  else
    echo "WARN   no baseline for $f (expected ${base#$SP/}); copied only"
  fi
done

# Guard: a leftover eval_only means a test-only job was SIGKILLed before restoring the config.
grep -n "^eval_only" "$SP/neuralbench/defaults/config.yaml" && echo "WARN   eval_only present in defaults/config.yaml"

pip freeze > patches/pip-freeze.txt
conda env export --no-builds > patches/env.yml
python -c "import json,os; c=json.load(open(os.path.expanduser('~/.neuralbench/config.json'))); print(json.dumps(c, indent=2))" > patches/neuralbench_config.json
echo "done → patches/"
