# Setup on the DGX

Our account limits on partition `gpu_student`: **2 CPU · 16 GB RAM · 1 A100 (MIG slice, ~10 GB)**, shared across all
running jobs, one job at a time. NeuralBench's defaults assume a much larger cluster, so it needs the changes below.
`sacct` does not work on this cluster; use `squeue`, `sstat` and job logs instead.

## 1. Environment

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

Ignore NeuralBench's "No CUDA GPUs are available … reinstall torch" warning on CPU-only jobs:
it appears whenever a job has no GPU, and reinstalling would break the working build.

Optional, for checking submissions the way the organisers run them: `~/venvs/bocheck`
(`python -m venv --system-site-packages`, plus `benchopt`). **It is not isolated**: torch 2.6.0 and braindecode 1.8.1
come from the conda env; only benchopt is its own. The worker's real versions are unverified.

## 2. NeuralBench user config (`~/.neuralbench/config.json`)

See [`configs/neuralbench_config.example.json`](../configs/neuralbench_config.example.json). The critical line is:

```json
"CLUSTER": null
```

With `null`, every NeuralBench layer runs **inside the job we submit**. With `"auto"`, NeuralBench submits its own
child jobs, which deadlock against our quota. Consequence: **never run `neuralbench` directly on `dgx-login01`**:
always via `sbatch` (CPU-only analysis scripts on the login node are fine if they stay under ~16 GB).

## 3. Patches to the installed package

Recorded in [`patches/`](../patches); every installed file listed below has an identical copy there
(checked by sha256 on 2026-10-07; recheck before every sealed run).

| File (under `site-packages/neuralbench/` unless noted) | Change | Why |
|---|---|---|
| `tasks/eeg/image/config.yaml` | add `timelines.infra: {backend: ProcessPool, max_jobs: 1}` under `source` | default opened ~7 recordings at once → OOM on THINGS-EEG2 |
| `tasks/eeg/image/datasets/xu2024alljoined.yaml` | same block | `BrokenProcessPool` on Xu2024 |
| `tasks/eeg/image/datasets/xu2025alljoined_subjho.yaml` (new, local) | subject-held-out split: test subjects 9/12/15/18 | selection split |
| `defaults/config.yaml` | parent + EegExtractor `cpus_per_task: 2`, `mem_gb: 16`; **`limit_train_batches: 6000`** (step cap) and epoch cap per file in `patches/` | defaults asked for 64 GB / ~1 TB; recipe budget |
| `defaults/grid.yaml` | rests at `seed: [34]`; `NB_SEED` overrides per job | one seed per job |
| `main.py` line 114 | `delete_checkpoints_on_exit: bool = False` | keep `best.ckpt` for submissions |
| `model_factory.py` | `_HarnessReveWrapper` (see below); backups `.bak_harness`, `.bak_aug` | train on the harness preprocessing |
| `models/reve_harness*.yaml` (new, local) | `reve.yaml` minus the `neuro:` block, plus variants (lr, epochs, loss, sealed splits) | inherit harness preprocessing; `-m` only looks in the installed `models/` folder |
| `neuralfetch/studies/xu2025alljoined.py` | in `_load_timeline_events`, drop rows with duplicated `start` | colliding markers crash `list_segments` (TROUBLESHOOTING #19). 578 of 1.75M rows (0.033%) are dropped; see `results/prep_sealed1/collisions.csv` |

**Harness wrapper**: `_HarnessReveWrapper(_ReveWrapper)` interpolates windows to 200 samples, z-scores each window per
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
| Xu2025 | `ALLJOINED_ACCEPT_LICENCE=1 … --download` | ~128 GB (preprocessed_eeg 99 GB, raw_eeg 28 GB, stimuli ~1.3 GB incl. zip); training reads `raw_eeg`; prepare ~16 min, ~0.6 GB RAM |

Storage: `~/neuralbench_storage/{data,cache,save}`. THINGS-EEG2 used ~315 GB after unzipping.
Caches at 120 Hz exist for Xu2025 (1520 recordings) and THINGS-EEG2 (80 recordings); cache keys include frequency,
filter, scaler, notch and `picks`.

## 5. Running

```bash
sbatch slurm/nb.sbatch eeg image [--dataset NAME] [-m MODEL] [--prepare|--debug] [--retry]
NB_SEED=34 sbatch --export=ALL slurm/nb.sbatch eeg image -m reve_harness       # single seed
j=$(sbatch --parsable …); sbatch -d afterok:$j …                                 # chain
```

`slurm/nb.sbatch` environment switches (each restores `defaults/config.yaml` on exit):

- `NB_SEED=<n>`: seed for this job.
- `NB_EVAL_ONLY=1`: evaluate an existing checkpoint only.
- `NB_SAVE_PREDS=1`: also write `<uid>/test_predictions` (y_pred, y_true, metadata; ~770 MB).

After **every** job: `grep -n "eval_only\|save_test_predictions" <neuralbench>/defaults/config.yaml` must print
nothing (it is expected to be non-empty only while a save-preds/eval-only job is running).

Exact recipe commands (SHO-H, sealed-A, reruns) are in `docs/SEALED_RETRAIN.md`. Run one seed per job:
several seeds in one process leaked RAM until OOM.

Re-running an identical config reuses the same uid/folder: `--retry` returns the cached result, `--force`
**overwrites `best.ckpt`**. For a determinism rerun use a model YAML that changes only an unused key
(e.g. `dummy.rerun`) and back up the original first (TROUBLESHOOTING #24).

Checkpoints: raw Lightning `best.ckpt` must be converted before use with `-c` or export
(keep `model.*` keys, strip the leading `model.`, drop `loss.temperature` → 146 keys).
`tools/export_submission.py --channels xu2025|things63` writes `weights.pt`; check with
`tools/solver_equivalence.py` (NeuralBench vs Solver, max diff must be 0.0) before building the zip with `zip -j`.

Memory reference (MaxRSS): THINGS-EEG2 prepare 14.4 GB · EEGNet debug ~2 GB · REVE debug ~6.8 GB ·
Xu2025 full training 12–14.3 GB (of 16).