# Xu2025 SHO-H split parity: NeuralBench 0.3.1 vs 0.4.0

**Status: BLOCKED for the requested 0.4.0 preparation; split and onset parity NOT VERIFIED.** The required NEMAR BIDS dataset is not present locally. A fresh download was not started because the task explicitly prohibits assuming permission for the approximately 220 GB download.

## Environment and repository

Checked with `/dgxa_home/se24ucse099/miniconda3/envs/neuralbench/bin/python`:

| Component | Version |
|---|---:|
| Python | 3.12.14 |
| neuralbench | 0.3.1 |
| neuralfetch | 0.3.1 |
| neuralset | 0.3.1 |
| neuraltrain | 0.3.1 |
| exca | 0.5.29 |

The DGX repository was `/dgxa_home/se24ucse099/NeurIPS2026-eeg-to-image`, branch `main`, `ahead 1` of `origin/main`; initial `git status --short --branch` showed no modified or untracked files. The report is the only file added by this check.

NeuralBench 0.4.0 staging is present under `/tmp/nb040`: its `neuralbench-0.4.0`, `neuralfetch-0.4.0`, `neuralset-0.4.0`, and `neuraltrain-0.4.0` wheels, plus unpacked source trees `unpacked`, `nf040`, `ns040`, and `nt040`. These were inspected without installing them.

## Dataset and cache availability

The local NeuralBench dataset directory `/dgxa_home/se24ucse099/neuralbench_datasets/Xu2025Alljoined` contains Hugging Face `raw_eeg` EDF files (1,581 EDFs) and cached Neuralset event tables under `/dgxa_home/se24ucse099/.cache/neuralset/name=Xu2025Alljoined-b7782d64`. The cache config reports `mode: cached`; it is reused by the existing 0.3.1 setup. It is not the input source expected by the 0.4.0 Xu2025 loader.

Specifically, the expected `/dgxa_home/se24ucse099/neuralbench_datasets/Xu2025Alljoined/download/nm000134` directory has zero files, and the local Xu2025 dataset tree has zero `*_events.tsv` files. Thus the NEMAR BIDS events and EDFs required by 0.4.0 are missing. No download or 0.4.0 preparation command was run. No 0.4.0 segment counts or event counts are claimed.

## NeuralBench 0.3.1 baseline

The exact existing SHO-H split output is recorded in `results/prep_sealed1/sealed_dryrun.json` and the corresponding `results/prep_sealed1/sealed_dryrun.log`. The `REF` run in `sealed_dryrun.py` resolves the `reve_harness` model on dataset `xu2025alljoined_subjho`; it is a CPU split/config dry run, not model training. The dataset YAML is preserved in `patches/current_neuralbench_tasks_eeg_image_datasets_xu2025alljoined_subjho.yaml`.

| Split | 0.3.1 segments | Subjects | Recordings |
|---|---:|---:|---:|
| Train | 847,118 | 16 (1–8, 10–11, 13–14, 16–17, 19–20) | 761 |
| Validation | 221,458 | same 16 | 199 |
| Test | 64,754 | 9, 12, 15, 18 | 64 |

The config uses `label == 'stim_test'` as test, validation by timeline with ratio 0.2 and random state 33. The held-out subjects contribute their `stim_test` events; other subjects contribute `stim_train`. These exact counts come from the saved preparation artifact, not an estimate.

The active 0.3.1 `Xu2025Alljoined._load_timeline_events` implementation is in the installed `neuralfetch/studies/xu2025alljoined.py`. It reads MNE `raw.annotations.to_data_frame(time_format=None)` from the Hugging Face EDF path, renames `onset` to `start`, maps annotations to image rows, and creates image paths from parsed values. The active source inspected does not apply a same-onset duplicate filter in this function. The prepared baseline table is cached; no attempt was made to regenerate or alter it. Earlier repository collision-check notes describe a local patch/history, so the precise historical installed-file state at the time of the saved dry run is not established by the current source snapshot.

The first ten 0.3.1 onsets were recovered from its existing cached event table `.../cache/data/run=1,session=1,subject=1-66feda4d-2a7efb0a.parquet`, selecting `type == 'Image'` and sorting by `start` (seconds from recording onset):

| Event | 0.3.1 onset (s) | 0.4.0 onset (s) | Absolute difference (ms) | Result |
|---:|---:|---:|---:|---|
| 1 | 0.453 | unavailable | unavailable | NOT VERIFIED |
| 2 | 0.672 | unavailable | unavailable | NOT VERIFIED |
| 3 | 0.871 | unavailable | unavailable | NOT VERIFIED |
| 4 | 1.090 | unavailable | unavailable | NOT VERIFIED |
| 5 | 1.305 | unavailable | unavailable | NOT VERIFIED |
| 6 | 1.504 | unavailable | unavailable | NOT VERIFIED |
| 7 | 1.722 | unavailable | unavailable | NOT VERIFIED |
| 8 | 1.937 | unavailable | unavailable | NOT VERIFIED |
| 9 | 2.156 | unavailable | unavailable | NOT VERIFIED |
| 10 | 2.371 | unavailable | unavailable | NOT VERIFIED |

Underlying cached values in seconds, before display rounding: `0.453074, 0.671800, 0.870997, 1.089723, 1.304543, 1.503739, 1.722465, 1.937285, 2.156011, 2.370831`.

## 0.4.0 loader and processing sequence

Inspected source: `/tmp/nb040/nf040/neuralfetch/studies/xu2025alljoined.py`, method `_load_timeline_events` (lines 142 onward). It builds the raw filename in the NEMAR layout `download/nm000134/sub-XX/ses-XX/eeg/sub-XX_ses-XX_task-images_run-XX_eeg.edf`, then reads the adjacent BIDS `*_events.tsv` with pandas. It renames `onset` to `start` and `trial_type` to `label`.

The processing sequence is:

1. Mark every row whose `start` is duplicated using `duplicated(keep=False)` across the full TSV, regardless of event type or `stim_file`.
2. Keep only rows that are both not collided and have non-null `stim_file` (`keep = ~collided & events_df['stim_file'].notna()`).
3. Assign duration 0.1 and type `Image`, derive stimulus paths, and append the EEG marker.

Thus same-onset removal is applied **before** filtering rows with missing `stim_file` (including non-image markers). The source inspection establishes this order, but the missing BIDS tables prevent determining how many rows were present, how many non-image or duplicate-onset rows were removed, how many survived, or whether malformed events existed for this dataset. Do not transplant collision counts from the HF annotation audit: they refer to a different event source.

The two versions are not demonstrated to have loader/source parity: 0.3.1 consumes Hugging Face EDF annotations, while the staged 0.4.0 loader consumes NEMAR BIDS TSV sidecars; their event conversion/filtering also differs. Whether the BIDS-derived rows nevertheless yield equivalent events and splits is unknown without the NEMAR data and a successful 0.4.0 preparation.

The staged 0.4.0 audit helper `/tmp/nb040/audit_team_yaml_040_failure.py` records an expected configuration-port failure when loading the copied 0.3.1 task config under 0.4.0 (`ConstructorError` for `neuralbench.defaults.metrics`). This is a second compatibility issue to resolve before a safe preparation can run, even if the BIDS data becomes available. It was inspected, not executed as part of this task.

## Comparisons and thresholds

| Metric | NeuralBench 0.3.1 | NeuralBench 0.4.0 | Difference | Result |
|---|---:|---:|---:|---|
| Train segments | 847,118 | unavailable | unavailable | NOT VERIFIED |
| Validation segments | 221,458 | unavailable | unavailable | NOT VERIFIED |
| Test segments | 64,754 | unavailable | unavailable | NOT VERIFIED |

Segment percentage difference cannot be calculated because no 0.4.0 count exists. Therefore none of the segment comparisons can be called a pass against the 1% threshold. The first ten onset differences likewise cannot be calculated against the 10 ms threshold. No missing comparison is treated as passing.

## Verdict

- **A. Segment-count parity — NOT VERIFIED.** Exact 0.3.1 counts are known; the 0.4.0 preparation did not run.
- **B. Event-onset parity — NOT VERIFIED.** Exact first ten cached 0.3.1 onsets are known; corresponding NEMAR/0.4.0 events are unavailable.
- **C. Event-source and loader-processing parity — FAIL (not equivalent implementations).** The sources and event handling sequence differ as described above. This does not establish whether resulting segment outputs differ.
- **D. Overall evidence for split equivalence — NOT VERIFIED.** The targeted parity comparison remains incomplete; no claim is made about audit-reproducible trained weights.

## Commands and actions

Read-only inspection commands included:

```bash
git status --short --branch
/dgxa_home/se24ucse099/miniconda3/envs/neuralbench/bin/python -c 'import sys, importlib.metadata as m; print("python",sys.executable); print("python_version",sys.version.split()[0]); names=["neuralbench","neuralfetch","neuralset","neuraltrain","exca"]; [print(n, m.version(n)) for n in names]'
ls -la /tmp/nb040
du -sh /tmp/nb040
rg -n -i '847[, ]?000|64[, ]?754|847000|64754|train.*segments|validation.*segments|test.*segments|subjho|xu2025alljoined_subjho' results patches logs docs README.md
find /dgxa_home/se24ucse099/neuralbench_datasets/Xu2025Alljoined/download/nm000134 -type f
find /dgxa_home/se24ucse099/neuralbench_datasets/Xu2025Alljoined/download -type f -name '*_events.tsv'
```

An additional read-only Python query inspected the installed 0.3.1 loader with `inspect.getsource`, read the existing cached parquet with `pandas.read_parquet`, selected its first ten `Image` rows ordered by `start`, and printed the timestamps. The 0.4.0 source was read directly from the staged source tree. No 0.4.0 preparation command was run because the required NEMAR dataset was absent; no download was started.

No training, model initialization, inference, GPU/Slurm job, package modification, dataset/cache mutation, Git commit, registry change, or Codabench upload occurred. No tests were run.

## Remaining blocker

To finish the requested 0.4.0 comparison, the team must make the NEMAR `nm000134` BIDS data available locally (or explicitly authorize its large download) and provide/approve a compatible 0.4.0 dataset config that avoids the recorded metrics-path port error. Until then, the 0.4.0 counts and onsets remain unavailable.
