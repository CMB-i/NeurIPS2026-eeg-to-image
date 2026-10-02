# Setup on the Mahindra University DGX

Our account limits on partition `gpu_student`: **2 CPU · 16 GB RAM · 1 A100**, shared across all
running jobs. NeuralBench's defaults assume a much larger cluster, so it needs the changes below.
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

## 2. NeuralBench user config (`~/.neuralbench/config.json`)

See [`configs/neuralbench_config.example.json`](../configs/neuralbench_config.example.json). The
critical line is:

```json
"CLUSTER": null
```

With `null`, every NeuralBench layer runs **inside the job we submit**. With `"auto"`, NeuralBench
submits its own child jobs, which deadlock against our quota (parent holds all CPUs, child waits
forever). Consequence: **never run `neuralbench` directly on `dgx-login01`**: always via `sbatch`.

## 3. Patches to the installed package

Recorded as diffs in [`patches/`](../patches) by `tools/snapshot_cluster.sh`.

| File (under `site-packages/neuralbench/`) | Change | Why |
|---|---|---|
| `tasks/eeg/image/config.yaml` | add `timelines.infra: {backend: ProcessPool, max_jobs: 1}` under `source` | default opened ~7 recordings at once → OOM on THINGS-EEG2 |
| `tasks/eeg/image/datasets/xu2024alljoined.yaml` | same block | `BrokenProcessPool` on Xu2024 |
| `defaults/config.yaml` | parent + EegExtractor `cpus_per_task: 2`, `mem_gb: 16` | defaults asked for 64 GB / ~1 TB |
| `main.py` line 114 | `delete_checkpoints_on_exit: bool = False` | keep `best.ckpt` for submissions |

Any new dataset config (e.g. `xu2025alljoined.yaml`) needs the same `max_jobs: 1` block.

## 4. Data

| Dataset | How we got it | Gotchas |
|---|---|---|
| Xu2024 | `neuralbench … --download` | OSF 403/502 → zero-byte `.fif`s; nested `xu2024/` folder had to be flattened; needs NSD images (73k PNGs streamed out of `nsd_stimuli.hdf5`) |
| THINGS-EEG2 EEG | `slurm/figshare_dl.sbatch` | the built-in Figshare downloader holds each ~12 GB zip **in RAM** → OOM; our script streams with `wget -c` + MD5 check |
| THINGS-EEG2 images | `slurm/dl_retry.sbatch` | OSF 502s → retry loop; THINGS-images needs `NEURALFETCH_THINGS_PASSWORD` (from `password_images.txt` at osf.io/jum2f, licence: research/non-commercial, no redistribution). Store it in `~/.things_pwd` (chmod 600), **never in git** |

Storage: `~/neuralbench_storage/{data,cache,save}`. THINGS-EEG2 used ~315 GB after unzipping.

## 5. Running

```bash
sbatch slurm/nb.sbatch eeg image [--dataset NAME] [-m MODEL] [--prepare|--debug] [--retry]
NB_SEED=34 sbatch --export=ALL slurm/nb.sbatch eeg image -m reve    # single seed
j=$(sbatch --parsable …); sbatch -d afterok:$j …                       # chain
```

Run one seed per job: several seeds in one process leaked RAM until OOM.

Memory reference (MaxRSS): THINGS-EEG2 prepare 14.4 GB · EEGNet debug ~2 GB · REVE debug ~6.8 GB.
