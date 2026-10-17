# Xu2025 loader: local collision fix vs upstream neuroai PR #276

Checked 2026-10-13. CPU only: nothing was trained, no installed file was changed, and no jobs were touched.

## Answer

**(a) The two fixes give identical segments, so nothing changes.**

Upstream PR #276 and our local patch apply the same rule at the same point in the loader. Re-reading all 1,520 raw EDF annotation tables showed that, in every recording, the two rules keep exactly the same events.

The train/val/test segment counts used by SHO-H, THINGS-INIT and SEALED-A all follow exactly from that kept set. The test set is 64,754 segments over 200 images under either rule. Our reported scores could not have been affected by using our patch instead of the upstream fix.

## 1. Installed versions

```
Name: neuralbench   Version: 0.3.1
Name: neuralfetch   Version: 0.3.1
Name: neuralset     Version: 0.3.1
Location: /dgxa_home/se24ucse119/miniconda3/envs/neuralbench/lib/python3.12/site-packages
```

The installed neuralfetch **predates the fix**. The pristine copy of the loader (`neuralfetch/studies/xu2025alljoined.py.bak`, saved before our edit) has git blob `977660038`. That is exactly the base blob in the PR's diff header (`index 977660038..addbf93e7`). The installed, patched file has blob `f4aa7b682`.

The dist-info is dated 2026-09-25. The PR was merged on 2026-09-21, so that release date does not settle the question on its own; the matching blob does.

## 2. Upstream fix (PR #276)

**"fix(neuralfetch): drop ambiguous same-onset markers in Alljoined-1.6M"**, merged 2026-09-21 by hubertjb (merge commit b7a85ea). There is no linked issue; the PR says "None filed; reported directly against the Track 1 guide".

**The bug.** In some recordings the Emotiv marker stream stalls and then flushes several trial markers with the same timestamp. For example, in sub-01/session_04/block_08, five different image ids share t = 3.437122 s. `neuralset` `list_segments` refuses duplicate (type, timeline, start) trigger rows:

> ValueError: 5 triggers of the same type start at the same time on the same timeline

That error aborts `neuralbench eeg image --dataset xu2025alljoined`, including `--debug`.

**The fix.** Within each recording, it drops *every* annotation that shares an exact onset with another annotation (`keep=False`). It does not keep one survivor, jitter onsets or change the segmenter, because the true image for a stalled marker cannot be recovered. No test was added.

```diff
@@ -188,6 +189,10 @@ def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
         # extract annotations
         events_df = raw.annotations.to_data_frame(time_format=None)
         events_df.rename(columns={"onset": "start"}, inplace=True)
+        # the marker stream stalls and flushes several markers on one timestamp
+        # (29/1525 recordings, 160 markers): the evoking image is unrecoverable
+        collided = events_df["start"].duplicated(keep=False)
+        events_df = events_df[~collided].reset_index(drop=True)
         # stimulus presentation defined in the study as 100ms
         events_df["duration"] = 0.1
         events_df["type"] = "Image"
```

The second hunk only adds the docstring note "Markers sharing an onset are dropped as ambiguous; handled in code."

## 3. Our fix

`patches/neuralfetch_studies_xu2025alljoined.py.diff`, installed 2026-10-02:

```diff
@@ -191,6 +191,8 @@
         events_df["duration"] = 0.1
         events_df["type"] = "Image"
+        # drop trials whose marker time collides with another (ambiguous image)
+        events_df = events_df[~events_df.duplicated(subset=["start"], keep=False)].reset_index(drop=True)
```

It applies the same rule in the same function, on the same per-recording table, before the stim_train/stim_test filter. The only differences are form and position:
- It uses `DataFrame.duplicated(subset=["start"])`, where upstream uses `Series.duplicated()`; these are the same thing.
- It sits two lines later, after the constant `duration` and `type` columns are set, which cannot change which rows are duplicates.

From `results/prep_sealed1/collisions.log`:

```
stim_train total 1335922  dropped 306  kept 1335616  (0.023%)
stim_test  total  324308  dropped  63  kept  324245  (0.019%)
other      total   92660  dropped 209  kept   92451  (0.226%)
TOTAL rows 1752890  dropped 578 (0.033%)  kept 1752312; recordings with any drop: 115/1520; collision groups: 277
```

In the held-out test subjects (9/12/15/18), 2 stim_test rows are dropped: one in subject 9 and one in subject 15.

`tools/XU2025_CACHE_FIX.md` describes an older cache-cleaning workaround from before the loader patch. That workaround dropped all Image rows with a shared (timeline, start) before the filter: 578 rows, the same set the loader patch now drops.

### Why the PR says "160 markers in 29 recordings" when the code drops 578

160 rows in 29 recordings is what `list_segments` complains about. It checks only stim rows, after the filter and with no fix applied. I reproduced that count exactly (see below).

The PR's code, like ours, drops all 578 same-onset annotations. That includes 209 non-stim `other` rows and stim rows that only collided with an `other` row, all in 115 recordings. The "160" in the comment describes the error, not what the code removes.

## 4. Equivalence, measured

Script: `results/loader_check/compare_rules.py` (output `per_recording.csv`; upstream diff saved as `pr276.diff`). It re-reads the raw EDF annotations of all 20 × 4 × 19 recordings without loading the signal, using the study's own file lookup. On each recording it applies the upstream lines and our lines exactly as written, then compares the resulting event tables with `DataFrame.equals`. It took 3 min 56 s and peaked at 0.57 GB.

```
recordings: 1520 | identical kept-event tables (upstream vs ours): 1520 / 1520
raw rows 1752890 | kept upstream 1752312 | kept ours 1752312 | dropped 578 | recordings with drops 115
segmenter-criterion colliding rows (stim only, no fix): 160 in 29 recordings
stim_train: upstream 1335616  ours 1335616
stim_test: upstream 324245  ours 324245
stim_test of subjects 9/12/15/18: upstream 64754  ours 64754
```

The segments per split come from the earlier CPU dry-run on the cached event tables (`results/prep_sealed1/sealed_dryrun.json`). They reconcile exactly with the kept counts above:

| config | train | val | test | check |
|---|---|---|---|---|
| SHO-H / THINGS-INIT (`xu2025alljoined_subjho`) | 847,118 (761 rec) | 221,458 (199 rec) | 64,754 (64 rec, 200 images) | train+val 1,068,576 = kept stim_train of the 16 training subjects; test = kept stim_test of 9/12/15/18 |
| SEALED-A | 1,197,566 | 138,050 | 64,754 | train+val 1,335,616 = all kept stim_train |

Every recording is present under both rules, because no recording loses all its rows, so the set of timelines is the same. The val split is drawn by timeline with a fixed seed (33), so train/val assignment is the same as well.

**The upstream rule does not change the 64,754-segment, 200-image test set.**

## 5. Consequence

**(a) Identical segments.** Our patch and upstream PR #276 keep the same events in every recording, so the training, validation and test segments are the same.

Results reported on the patched loader (SHO-H, THINGS-INIT, SEALED-A, warm-up THINGS runs aside) are what the fixed upstream release would give on the same data. Switching to the upstream fix would not affect them.

## Not verified

- **1,525 vs 1,520 recordings.** The PR says 1,525; we enumerate 20 subjects × 4 sessions × 19 blocks = 1,520. The PR changes nothing else in the loader (its base blob equals our original), so the enumeration code is the same. The 5 extra may be files outside that enumeration or in a different download. Their content is unchecked.
- **The upstream file at the merge commit.** I compared the PR diff, not a full checkout of `b7a85ea`. Later upstream commits to this file are not covered.
- **Whether a neuralfetch release contains the fix.** No pip release containing it was checked.
- **The PR page itself.** It was read through a summariser; the diff came from the raw `.diff` endpoint (23 lines, pasted above).
- **Segments per split.** These come from the earlier cached-event dry-run, not recomputed today. The reconciliation above is arithmetic on today's per-recording counts.
