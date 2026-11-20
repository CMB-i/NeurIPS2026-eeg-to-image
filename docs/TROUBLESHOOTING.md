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
| 18 | Xu2025 `--download`: `RuntimeError … CC-BY-NC-SA-4.0 … Set ALLJOINED_ACCEPT_LICENCE=1` | licence gate | read the licence, then `ALLJOINED_ACCEPT_LICENCE=1 sbatch --export=ALL …` (inline, never saved) |
| 19 | Xu2025 `ValueError: N triggers of the same type start at the same time` | some EDF annotations share one timestamp but carry different image ids, so the image is ambiguous | loader patch drops every row with a duplicated `start` (`patches/xu2025alljoined_loader.py`); 578 of 1.75M rows dropped |
| 20 | Patched loader but the same #19 error comes back | events are cached under `cache/name=Xu2025Alljoined-<hash>` and a failed experiment record is replayed | move that cache folder to `cache/_stale/`, rerun `--prepare --retry`, then rerun the training job with `--retry` |
| 21 | Split / data settings in a model YAML have no effect | with `--dataset X` the overlay is merged **after** the model YAML and its `=replace=` wipes those keys (`experiment_config.py:285-301`) | put the full `data.study` block in the model YAML and run **without** `--dataset` (sealed variants), or edit the overlay |
| 22 | `-c ckpt` loads nothing / key mismatch | raw Lightning `best.ckpt` keys have a `model.` prefix; `load_checkpoint` strips every "model." | convert: keep `model.*`, strip leading `model.`, drop `loss.temperature` (146 keys) |
| 23 | Job FAILED exit 120 `OSError(9, 'Bad file descriptor')` after a ~13 h log stall (job 25466, SHO-4), training had completed | unknown; coincided with the SSH/login outage, the next runs were fine | convert `best.ckpt`, run an eval-only job (`NB_EVAL_ONLY=1`); watch for a repeat |
| 24 | Need to rerun the same config (determinism test) but uid/folder is identical | `--retry` returns the cached result; `--force` overwrites `best.ckpt` | model YAML changing only an unused key (`dummy.rerun`) → new uid; back up the original checkpoint + sha256 first |
| 25 | SSH to `uni` hangs at "Offering public key"; password auth closes at once | Cursor's reconnect loop probably filled sshd's pending connections (MaxStartups); unconfirmed | quit Cursor completely, wait 3–5 min, one plain `ssh uni` |
| 26 | `rsync uni:…` on the DGX: "Could not resolve hostname uni" | the `uni` alias exists only in the Mac's `~/.ssh/config` | run rsync in a **Mac** terminal with a destination (e.g. `~/Downloads/`), verify with checksums |
| 27 | GPU idle for hours (≈4 h Oct 5, ≈13 h Oct 6, ≈27 h Oct 7) | queue ran dry while we were away | always chain 6–8 h of jobs; check `squeue` before leaving |
| 28 | `debug_submission.py` cannot test our zip; `benchopt` missing in the neuralbench env | the organisers' script trains their own solvers; benchopt not installed | `~/venvs/bocheck` (`--system-site-packages`, **not isolated**) + Simulated dataset; plus NeuralBench-vs-Solver equivalence on real batches |
| 29 | benchopt Simulated run: our Solver raises `input lacks N training channel(s)` | Simulated names its channels Fp1… (first 32 10-10 names), not the Emotiv set; also a width check when `n_outputs`≠1536 | expected deliberate behaviour; test with real names (`tools/solver_equivalence.py`) |
| 30 | Codabench run shows "Running" for a long time / red cancel button | queue wait; the red button cancels the submission | wait; if cancelled by accident, re-upload (a cancelled run does not cost a new score, scores were identical on re-upload) |
| 31 | `git`: `fatal: not a git repository` on the DGX | repo was a plain copy | local `git init` done 2026-10-07 (commits 886b300 → fbabb63), no remote; reconcile with GitHub from the Mac before pushing |
| 32 | Risk: our Solver would count channel "AFz" as missing | raw Emotiv EDFs label it "Afz" (61 of 62 sampled files); the Xu2025 loader renames it "AFz". A sealed loader that skips the rename gives a case mismatch, and the strict Solver would raise | `submission/submission_v3.py`: exact match first, then `casefold` match with a warning; 1–4 still-missing channels zero-filled with a warning, ≥5 raise; names colliding after casefold raise |
| 33 | Determinism question for the audit | rerun of an identical config needs a new uid (see #24) | rerun of SEALED-A-s33 (job 26077) reproduced `best.ckpt` bit for bit (sha256 `47fd1c69…0114`, same node dgxa); other nodes/GPUs untested |
| 34 | A pasted command with `# comment` after it fails or runs the comment words as arguments | zsh does not treat `#` as a comment in an interactive shell | paste commands only |
| 35 | Four "seeds" give identical scores | with `-c` loading every used weight, `NB_SEED` changes only an unused tensor; data seed is fixed | replicate with a different data seed or different init weights |
| 36 | `rsync` without excludes overwrote the Mac master docs with older DGX copies | DGX docs lag the Mac masters | `git checkout -- <the five docs>`; keep the excludes |
| 37 | Codabench upload of a 1 GB zip fails during transfer | size or timeout on a slow link (260-500 MB zips upload fine) | drop it, or upload from campus |
| 38 | `pip index versions neuralbench` shows only 0.0.1 | wrong venv or index | `conda activate neuralbench`, then `--index-url https://pypi.org/simple` |
| 39 | Cross-account file access on DGX: `ls /dgxa_home/<other-user>/...` returns "Permission denied" even for teammate's shared project | Home-dir default perms are `drwxr-x---`, blocking other-account traverse | Owner runs `chmod -R a+rX ~/<project>/` and `chmod a+x ~/` (grants read + dir-traverse to all); do NOT share logins |
| 40 | NeuralBench training hangs or crashes on first batch with `num_workers=10` | Our account quota is 2 CPUs; 10 DataLoader workers oversubscribe | Set `N_CPUS: 2` in `~/.neuralbench/config.json` (matches account quota). Equivalent to `num_workers=2` in the resolved uid.yaml. Does NOT change the trained checkpoint identity (not in uid hash) |
| 41 | `git log --oneline <hash>..HEAD` returns `fatal: ambiguous argument '<hash>..HEAD': unknown revision` | The commit was in a local-only repo that was later re-created with new history and pushed to GitHub; the original hash is gone | Audit team only sees GitHub history. Reference hashes that exist on `origin/main` (and tag `sealed-final`), not legacy local-only hashes |
## Useful commands

```bash
squeue -u $USER
sstat -j <jobid>.batch --format=JobID,MaxRSS,AveCPU
tail -40 ~/nb_logs/<jobid>.log
grep -E "top5_acc_subject-agg:|oom|Error|Killed" ~/nb_logs/<jobid>.log
grep -n "eval_only\|save_test_predictions" <neuralbench>/defaults/config.yaml   # must print nothing between jobs
srun --jobid=<jobid> --overlap --pty bash         # shell inside a running job
tail -n 8 logs/nb_<jobid>.log                     # not `tail -8` after a pipe
sha256sum <file>                                  # before/after touching any checkpoint
```