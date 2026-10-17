# Setup on the DGX

Our account limits on partition `gpu_student`: **2 CPU · 16 GB RAM · 1 A100 (MIG slice, 5-20 GB depending on what Slurm assigns)**, shared across all
running jobs, one job at a time. NeuralBench's defaults assume a much larger cluster, so it needs the changes below.
`sacct` does not work on this cluster; use `squeue`, `sstat` and job logs instead.

## 1. Environment

Our environment is neuralbench / neuralfetch / neuralset / neuraltrain **0.3.1** (`patches/env.yml`, `patches/pip-freeze.txt`).
0.4.0 has existed since 2026-10-10; we have **not** upgraded (see `results/version_check/`). Do not upgrade the working env.

```bash
conda create -n neuralbench python=3.12 -y
conda activate neuralbench
pip install neuralbench==0.3.1
# pip pulls a CUDA-13 torch that the DGX driver cannot run → replace it:
pip install --force-reinstall torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124
pip install tables==3.11.1        # needed by Xu2024Alljoined
conda env export > env.yml        # commit this
```

Check versions only inside the env: `conda activate neuralbench`, then `pip index versions neuralbench --index-url https://pypi.org/simple`
(another venv shows only the 0.0.1 placeholder).

Ignore NeuralBench's "No CUDA GPUs are available … reinstall torch" warning on CPU-only jobs:
it appears whenever a job has no GPU, and reinstalling would break the working build.

Optional, for checking submissions the way the organisers run them: `~/venvs/bocheck`
(`python -m venv --system-site-packages`, plus `benchopt`). **It is not isolated**: torch 2.6.0 and braindecode 1.8.1
come from the conda env; only benchopt is its own. The worker's real versions are unverified (a real warm-up upload of
Solver v3 ran without error).

## 2. NeuralBench user config (`~/.neuralbench/config.json`)

See [`configs/neuralbench_config.example.json`](../configs/neuralbench_config.example.json). The critical line is:

```json
"CLUSTER": null
```

With `null`, every NeuralBench layer runs **inside the job we submit**. With `"auto"`, NeuralBench submits its own
child jobs, which deadlock against our quota. Consequence: **never run `neuralbench` directly on `dgx-login01`**:
always via `sbatch` (CPU-only analysis scripts on the login node are fine if they stay under ~6 GB).

## 3. Patches to the installed package

Recorded in [`patches/`](../patches); every installed file listed below has an identical copy there
(checked by sha256 on 2026-10-13: 25 pairs, 0 mismatches; recheck before every sealed run).

| File (under `site-packages/neuralbench/` unless noted) | Change | Why |
|---|---|---|
| `tasks/eeg/image/config.yaml` | add `timelines.infra: {backend: ProcessPool, max_jobs: 1}` under `source` | default opened ~7 recordings at once → OOM on THINGS-EEG2 |
| `tasks/eeg/image/datasets/xu2024alljoined.yaml` | same block | `BrokenProcessPool` on Xu2024 |
| `tasks/eeg/image/datasets/xu2025alljoined_subjho.yaml` (new, local) | subject-held-out split: test subjects 9/12/15/18 | selection split |
| `defaults/config.yaml` | parent + EegExtractor `cpus_per_task: 2`, `mem_gb: 16`; **`limit_train_batches: 6000`** (step cap) and epoch cap per file in `patches/` | defaults asked for 64 GB / ~1 TB; recipe budget |
| `defaults/grid.yaml` | rests at `seed: [34]`; `NB_SEED` overrides per job | one seed per job |
| `main.py` line 114 | `delete_checkpoints_on_exit: bool = False` | keep `best.ckpt` for submissions |
| `main.py` (AUG-1, 2026-10-08) | passes `Experiment.dummy["harness_aug"]` to the model builder | AUG-1 was dropped; **inert unless a model yaml sets `dummy.harness_aug`** |
| `model_factory.py` | `_HarnessReveWrapper` (see below); optional train-only augmentation (inert); backups `.bak_harness`, `.bak_aug` | train on the harness preprocessing |
| `models/reve_harness*.yaml` (new, local) | `reve.yaml` minus the `neuro:` block, plus variants (lr, epochs, loss, sealed splits) | inherit harness preprocessing; `-m` only looks in the installed `models/` folder |
| `models/reve_harness_sealed_final.yaml` (new, local) | = `reve_harness_sealed_a.yaml` + explicit `trainer_config.monitor: val/batch_top5_acc` | no-op on 0.3.1 (same uid as SEALED-A-s33); blocks the 0.4.0 default `val/batch_inv_norm_rank_mean` |
| `neuralfetch/studies/xu2025alljoined.py` | in `_load_timeline_events`, drop rows with duplicated `start` | colliding markers crash `list_segments` (TROUBLESHOOTING #19). 578 of 1.75M rows (0.033%) are dropped; see `results/prep_sealed1/collisions.csv`. **Identical to upstream PR #276** (same kept events in all 1,520 recordings); 0.4.0 includes it, and our patch no longer applies there and is not needed |

**Harness wrapper**: `_HarnessReveWrapper(_ReveWrapper)` interpolates windows from 120 to 200 samples, z-scores each window per
channel (population std, clamp_min 1e-6) and clamps ±15; REVE is built with `n_times=200`; state-dict keys unchanged
(144 REVE-side keys). Log line to look for: `HARNESS WRAPPER ACTIVE in_samples=120 -> 200, clamp=15`.

Config merge order: defaults → task config → model YAML → dataset overlay (deep merge; `=replace=: true` replaces).
**A dataset overlay passed with `--dataset` silently overrides split settings in the model YAML** (TROUBLESHOOTING #21).

Any new dataset config needs the same `max_jobs: 1` block.

## 4. Data

| Dataset | How we got it | Gotchas |
|---|---|---|
| Xu2024 | `neuralbench … --download` | OSF 403/502 → zero-byte `.fif`s; nested `xu2024/` folder had to be flattened; needs NSD images (73k PNGs streamed out of `nsd_stimuli.hdf5`) |
| THINGS-EEG2 EEG | `slurm/figshare_dl.sbatch` | the built-in Figshare downloader holds each ~12 GB zip **in RAM** → OOM; our script streams with `wget -c` + MD5 check |
| THINGS-EEG2 images | `slurm/dl_retry.sbatch` | OSF 502s → retry loop; needs `NEURALFETCH_THINGS_PASSWORD` (from `password_images.txt` at osf.io/jum2f; research/non-commercial, no redistribution). Store in `~/.things_pwd` (chmod 600), **never in git** |
| Xu2025 | `ALLJOINED_ACCEPT_LICENCE=1 … --download` (HuggingFace, via 0.3.1) | ~128 GB (preprocessed_eeg 99 GB, raw_eeg 28 GB, stimuli ~1.3 GB incl. zip); training reads `raw_eeg`; prepare ~16 min, ~0.6 GB RAM. 0.4.0 would use NEMAR `nm000134` instead (unmeasured) |

Storage: `~/neuralbench_storage/{data,cache,save}`. THINGS-EEG2 used ~315 GB after unzipping.
Caches at 120 Hz exist for Xu2025 (1520 recordings) and THINGS-EEG2 (80 recordings); cache keys include frequency,
filter, scaler, notch and `picks`.

## 5. Running

```bash
sbatch slurm/nb.sbatch eeg image [--dataset NAME] [-m MODEL] [--prepare|--debug] [--retry]
NB_SEED=34 sbatch --export=ALL slurm/nb.sbatch eeg image -m reve_harness       # single seed
j=$(sbatch --parsable …); sbatch -d afterany:$j …                                # chain (nb.sbatch refuses a modified config)
```

`slurm/nb.sbatch` environment switches (each restores `defaults/config.yaml` on exit):

- `NB_SEED=<n>`: seed for this job.
- `NB_EVAL_ONLY=1`: evaluate an existing checkpoint only.
- `NB_SAVE_PREDS=1`: also write `<uid>/test_predictions` (y_pred, y_true, metadata; ~770 MB).

After **every** job: `grep -n "eval_only\|save_test_predictions" <neuralbench>/defaults/config.yaml` must print
nothing (it is expected to be non-empty only while a save-preds/eval-only job is running). `nb.sbatch` also prints a
`post-run config check: N` line at the end of each log.

Exact recipe commands (SHO-H, sealed-A, reruns) are in `docs/SEALED_RETRAIN.md`. Run one seed per job:
several seeds in one process leaked RAM until OOM. Which MIG slice a job gets varies (1g.5gb to 4g.20gb) and so does
its wall time (1h27 to 5h14 for the same recipe).

Re-running an identical config reuses the same uid/folder: `--retry` returns the cached result, `--force`
**overwrites `best.ckpt`**. For a determinism rerun use a model YAML that changes only an unused key
(e.g. `dummy.rerun`) and back up the original first (TROUBLESHOOTING #24).

Checkpoints: raw Lightning `best.ckpt` must be converted before use with `-c` or export
(keep `model.*` keys, strip the leading `model.`, drop `loss.temperature` → 146 keys).
`tools/export_submission.py --channels xu2025|things63` writes `weights.pt`; check with
`tools/solver_equivalence.py` (NeuralBench vs Solver, max diff must be 0.0) before building the zip with `zip -j`.

Memory reference (MaxRSS): THINGS-EEG2 prepare 14.4 GB · EEGNet debug ~2 GB · REVE debug ~6.8 GB ·
Xu2025 full training 12–14.3 GB (of 16).

## 6. Getting results to the Mac (git lives on the Mac)

The DGX repo has no GitHub remote; do not push from the DGX. A results bundle job (`slurm/bundle_results.sbatch`)
writes `~/bundles/results_bundle_<stamp>.tar.gz` (text files only, under 100 MB) and `~/bundles/LATEST.txt` (path, sha256).
On the Mac: `scp uni:~/bundles/LATEST.txt .`, `scp "uni:$(head -1 LATEST.txt)" ~/Desktop/`, check the sha256, extract into
the repo, then `git checkout -- <the five master docs>` (the Mac versions are newer), check that
`git status --short | grep -E '\.(pt|zip|ckpt|npz|npy|gz)$'` prints nothing, commit and push. Weights, zips and checkpoints
stay out of git: back them up with `scp` and record their sha256 in the registry.