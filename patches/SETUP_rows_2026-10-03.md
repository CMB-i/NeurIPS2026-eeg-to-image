# Rows to merge into docs/SETUP.md §3 (DGX edits of 2026-10-03)

| File (under `site-packages/neuralbench/`) | Change | Why |
|---|---|---|
| `callbacks.py` (`_collate_outputs`) | keep every 8th test/val batch only (backup `callbacks.py.bak`) | test-stage OOM at 324k segments on 16 GB (jobs 25362, 25364) |
| `callbacks.py` (`_compute_metrics`) | log `segments per subject` before retrieval metrics (backup of previous state `callbacks.py.bak2_every8th`) | check subject coverage of the 1/8 subsample; log-only |
| `defaults/config.yaml` | restored to n_epochs 5, limit_train/val_batches null after test-mode run; test-mode copy `config.yaml.bak4_testmode` | |
| `tasks/eeg/image/datasets/xu2025alljoined_subjho.yaml` | NEW dataset variant: subject-held-out (9, 12, 15, 18 test-only; others train-only); `source:` identical to `xu2025alljoined.yaml` | model selection metric; offline check: test 64,754 trials / 4 subjects / 200 images, train+val 1,068,576 / 16 subjects, zero subject or image overlap |

`slurm/nb.sbatch` (in git):
- `--gres=gpu:1` (MIG slice). A full A100 (`gpu:a100:1`) was tried on 2026-10-03 and reverted: the
  scheduler estimated a 5-day wait (job 25367, cancelled). Do not request a full A100 unless decided.
- `NB_EVAL_ONLY=1`: adds `eval_only: true` to `defaults/config.yaml` for that job only (no CLI flag exists;
  `Experiment.eval_only`, main.py:91, skips fit and tests the `-c` weights in memory; it shows up as
  `eval_only=True` in the save-folder UID). One restore trap is shared with `NB_SEED`.
- Restore safety, tested: the EXIT trap restores on normal exit, errors and SIGTERM (scancel / time limit,
  to bash or the whole process group) but not on SIGKILL. So every job now starts by restoring
  `*.job<id>` backups left by jobs that are no longer running, and it refuses to start if `eval_only` is
  present without `NB_EVAL_ONLY=1`.

`tools/` (in git): `xu2025_cache_{diagnose,clean,verify}.py` + `_xu2025_cache.py` + `XU2025_CACHE_FIX.md`
(the cache workaround, reproducible on another account). `snapshot_cluster.sh` now covers callbacks.py,
model_factory.py, main.py, defaults/config.yaml, tasks/eeg/image/config.yaml, all three xu yamls and the
neuralfetch loader. Each is diffed against its earliest backup, listed explicitly in the script.

TROUBLESHOOTING #19 (colliding markers), correction: the cache cleanup on 2026-10-02 used ALL Image rows
before `filter_stimuli` (578/100 rows dropped). The segmenter only rejects 160/60 (stim rows after the
filter), so 209 stim trials (50 of them stim_test) were dropped unnecessarily. Harmless for correctness.
Re-cleaning with `xu2025_cache_clean.py --apply` (reads `.orig`) would restore them, but it changes the
data relative to EXP-A.

`defaults/config.yaml`, 2026-10-03 ~23:10: `limit_train_batches: 6000` (was null; backup `config.yaml.bak5`).
About 36% of a full Xu2025 epoch (~16.6k steps). GLOBAL: applies to every later job on this account until set back to null.

## 2026-10-04 additions
| File (under `site-packages/neuralbench/`) | Change | Why |
|---|---|---|
| `models/reve_harness.yaml` | NEW: copy of reve.yaml with the whole `data.neuro` block removed, so task/default preprocessing applies (120 Hz, [0.1,75], notch 50/60, baseline [0,0.2], RobustScaler, clamp 20). Copy: `patches/reve_harness.yaml` | train under the Codabench harness preprocessing |
| `model_factory.py` | `_HarnessReveWrapper(_ReveWrapper)`; for `NtReve` when window != 200 samples: build REVE with n_times=200 and wrap (linear resample to 200, per-window per-channel z-score, clamp 15). Asserts identical state_dict keys; logs `HARNESS WRAPPER ACTIVE`. Backup `model_factory.py.bak_harness`; diff `patches/model_factory_harness.diff` | REVE cannot take 120-sample input (unfold size 200). No-op for `-m reve` (200 samples) |
