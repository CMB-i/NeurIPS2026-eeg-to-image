# Xu2025 "triggers … start at the same time" — cache fix for a separate DGX account

For: Krithi (own account, own install, own `~/neuralbench_storage`). Written 2026-10-03.
Scripts: `tools/_xu2025_cache.py` (shared), `xu2025_cache_diagnose.py`, `xu2025_cache_clean.py`,
`xu2025_cache_verify.py`. Copy all four into one folder. They only use pandas/pyarrow/yaml from the
`neuralbench` env and read `~/.neuralbench/config.json` for `CACHE_DIR` / `SAVE_DIR`. They are safe on the
login node; none of them runs NeuralBench.

## What the error actually checks (verified, read from the code)

`neuralset/segments.py`, `list_segments`, lines 401–410:

```python
keys = ["type", "timeline", "start"]
collisions = trigger_df[trigger_df.duplicated(subset=keys, keep=False)]
```

- **Rows checked:** `trigger_df` = only the trigger rows (`type in ['Image']`), and only from the events
  *after* the study transforms. For Xu2025 that means after `filter_stimuli`, which keeps only Image rows
  labelled `stim_train` / `stim_test`.
- **Comparison:** exact float equality on `start`. There is no rounding and no grouping beyond
  type+timeline+start.
- **Check against our data:** on our uncleaned caches this criterion gives **160** (full) and **60**
  (debug) rows. These are exactly the counts in the `ValueError` lines of our failed job logs.

**This differs from what Charvi's account did.** Charvi's account dropped *all* Image rows with a shared
(timeline,start), before the filter: 578 / 100 rows. That is a superset. It also removed stim trials that
only collided with `debug`/`behav` rows, which the filter removes anyway (main cache: 418 extra rows, 209
of them stim trials, 50 of those test-image trials). It still works, but it loses data for no reason.
**Use the default `--criterion segmenter`.** `--criterion all-image` exists only to reproduce Charvi's
cache exactly.

**Every colliding group has different image ids:** in no group do the rows share a filepath. These are
not duplicated rows; they are different images sharing one EDF timestamp. Both rows are dropped because
the true image is unknown. The proper fix is the JSON `originalStartDatetime` timings plus a clean cache
rebuild; this cleanup is a workaround.

## Your symptom: "my scan finds 0 duplicates but the job still fails"

The diagnostic tests each explanation. Run it with the log of the failing job:

```bash
PY=~/miniconda3/envs/neuralbench/bin/python
$PY tools/xu2025_cache_diagnose.py --log logs/nb_JOBID.log     # JOBID = your failed job's number
```

| Explanation | What the diagnostic shows | Status |
|---|---|---|
| **A. Wrong parquet scanned** | Every Xu2025 parquet: the full cache `name=Xu2025Alljoined-HASH`, the debug cache `name=Xu2025Alljoined,query=subject_index--5-HASH`, `_stale/`, and `.orig`, each with its collision count. **`--debug` runs read the `subject_index` cache, not the full one.** | Verified on Charvi's account: both caches exist and both collide (60 vs 160). |
| **B. Job reads another cache folder** | `CACHE_DIR`/`SAVE_DIR` from your `config.json`. With `--log`, how many of the rows printed in the error each parquet actually contains. The parquet that matches is the one the job read. If none matches, the job sees a different `CACHE_DIR` (check the `config.json` / `$HOME` inside the job). | Logic tested on Charvi's account: 60/60 rows found in the `.orig` and stale files, 0/60 in the cleaned ones. |
| **C. Segmenter groups on something else** | Counts with the exact segmenter criterion next to naive variants (all Image, `keep=first`, `start` rounded to 3 dp). | **Ruled out from the code:** raw float, type+timeline+start, after the filter. A plain (timeline,start) scan over *all* Image rows can only find *more* collisions, never fewer. So if yours says 0 on the right file, the segmenter would also find 0 there. |
| **D. Replayed failure** (not on your list, and the most likely) | `save/` folders whose `job.pkl` holds a cached collision `ValueError`. | **Verified in exca** (`exca/task.py`): default mode `cached` returns a cached result "error or not" without rerunning. `--retry` recomputes only errors; `--force` recomputes everything. Charvi's account still has one such folder (EEGNet seed 34). |

If explanation D shows up, cleaning the cache is not enough on its own. The job must be rerun with
`--retry`.

## Steps

```bash
PY=~/miniconda3/envs/neuralbench/bin/python
# 1. diagnose (read-only)
$PY tools/xu2025_cache_diagnose.py --log logs/nb_JOBID.log
# 2. clean: dry run first, then apply (refuses to write while one of your jobs is RUNNING)
$PY tools/xu2025_cache_clean.py
$PY tools/xu2025_cache_clean.py --apply
# 3. verify: exit code 0 = all PASS
$PY tools/xu2025_cache_verify.py
# 4. short debug run; --retry so a cached failure is recomputed instead of replayed
sbatch slurm/nb.sbatch eeg image --dataset xu2025alljoined -m reve --debug --retry
```

What the clean script does:
- **Backups:** the first `--apply` copies each parquet to `<file>.orig`. Every later run reads from
  `.orig`, so it is safe to re-run and never drops rows twice. Tested: apply → re-apply →
  `all-image` → `segmenter` gives the same final file.
- **If you already edited a cache by hand:** with no `.orig`, that edited file becomes the "original".
  Look at the diagnostic's counts first.
- **Format:** it keeps the original row index (stored as `__index_level_0__`). That is the layout
  Charvi's training and test jobs ran on.

**After the debug run**, compare its log line `Dataset summary` (Image rows, summed over
train/val/test) with the verify script's "Image rows after filter_stimuli" for the debug cache. If they
are equal, the job really read the cleaned file. On Charvi's account the full cache gives 1,659,861 both
ways (job 25365).

## Your install also needs (the cache fix alone is not enough)

All of these are under `site-packages/neuralbench/` unless stated. Back up each file before editing it.
1. **`tasks/eeg/image/config.yaml`:** set `target.batch_size: 8`. DINOv2-giant OOMs on a MIG slice
   otherwise.
2. **`defaults/config.yaml`:** set the EEG extractor's `keep_in_ram: false` (line 73 on Charvi's copy).
3. **`callbacks.py`, `_collate_outputs`:** keep only every 8th batch. Without it the test stage is killed
   after "Test segments: 324245". Copy: `patches/callbacks.py` (this copy also has a log-only "segments
   per subject" line).
4. **`model_factory.py`:** a second `load_checkpoint` call after the downstream wrapper is built.
   Otherwise `-c/--checkpoint` never restores the probe. Copy: `patches/model_factory.py`.
5. **`tasks/eeg/image/datasets/xu2025alljoined.yaml`:** set `timelines.infra.max_jobs: 1`. Plus
   `ALLJOINED_ACCEPT_LICENCE=1` for the download, and `"CLUSTER": null` in `~/.neuralbench/config.json`.

**The loader patch** (`neuralfetch/studies/xu2025alljoined.py`, which drops duplicate starts per timeline)
**never took effect inside Charvi's jobs.** Event caches rebuilt after the patch (17:39, 17:58, 18:24 on
2026-10-02) are the same size, byte for byte, as the pre-patch build and still contain 160 collisions. No
per-timeline Xu2025 cache was found that would explain this. **The cause is unknown.** Do not rely on the
loader patch; run the cache cleanup.
