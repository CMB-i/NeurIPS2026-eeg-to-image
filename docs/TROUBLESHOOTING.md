# Troubleshooting log

Every failure we hit, in the order we hit it. Check here before debugging something "new".

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | `torch.cuda.is_available()` False / driver errors | pip installed torch 2.14 + CUDA 13 | pin torch 2.6.0 `cu124` (SETUP §1) |
| 2 | Slurm rejects job: memory association limit | NeuralBench requests 64 GB | `mem_gb: 16`, `cpus_per_task: 2` |
| 3 | Xu2024: `No timeline found` | data nested in extra `xu2024/` folder | move `raw/`, `05_125/` up one level |
| 4 | Xu2024: crash on two recordings | OSF 403/502 left zero-byte `.fif` | `find … -size 0`, delete, re-download |
| 5 | Xu2024 needs NSD images; extraction `Killed` | `f["imgBrick"][:]` loads 73k images into RAM | stream one image at a time, skip existing |
| 6 | `BrokenProcessPool` | timeline loader `max_jobs: 128` | `max_jobs: 1` |
| 7 | Child job asks for ~1 TB RAM | EegExtractor defaults | `mem_gb: 16` |
| 8 | Parent RUNNING, child PENDING `AssocGrpCpuLimit` forever | NeuralBench submits nested Slurm jobs; quota is one job | **`"CLUSTER": null`** + launch via `sbatch` |
| 9 | Job waits forever, log repeats `sacct … Connection refused` | stale `inflight.db` rows from a cancelled job; `sacct` broken on cluster | delete rows from every `inflight.db` (done automatically in `nb.sbatch`) |
| 10 | Run dies when laptop sleeps | `srun --pty` tied to SSH | use `sbatch` (or `tmux` for interactive) |
| 11 | `--prepare` says "already cached/running … 1 still running" | experiment record of a cancelled job | move the stale folder under `save/…/_stale/` |
| 12 | THINGS-EEG2 download: RSS climbs ~3 MB/s, nothing on disk | Figshare downloader buffers whole file (`response.content`) | `slurm/figshare_dl.sbatch` (wget, 4 parallel, MD5) |
| 13 | `--wrap` job: `CondaError: Run 'conda init'` | `--wrap` runs `/bin/sh`, no `source` | use a `#!/bin/bash` script |
| 14 | `THINGS-images requires accepting a licence agreement` | password gate | `NEURALFETCH_THINGS_PASSWORD` from `~/.things_pwd` |
| 15 | THINGS-EEG2 prepare `oom_kill` | default config has no `max_jobs` override → ~7 recordings in parallel | add the `max_jobs: 1` block to `tasks/eeg/image/config.yaml` |
| 16 | 2nd seed of a full run `OUT_OF_MEMORY` (15.8 GB) | RAM not released between seeds in one process | one seed per job via `NB_SEED` |
| 17 | `DependencyNeverSatisfied` | an upstream job in the chain failed | `scancel` the chain, read upstream log tail, fix, requeue |

## Useful commands

```bash
squeue -u $USER
sstat -j <jobid>.batch --format=JobID,MaxRSS,AveCPU
tail -40 ~/nb_logs/<jobid>.log
grep -E "top5_acc_subject-agg:|oom|Error|Killed" ~/nb_logs/<jobid>.log
srun --jobid=<jobid> --overlap --pty bash         # shell inside a running job
```
