# neuralbench 0.4.0 vs installed 0.3.1

Checked 2026-10-15. Nothing was installed or upgraded: `pip list` in the `neuralbench` env still shows 0.3.1 for all four packages. No installed file was changed, no jobs were touched and nothing was committed. Sources were downloaded as sdists into `~/tmp/nb040` and `~/tmp/nb031`, then extracted to `~/tmp/x040` and `~/tmp/x031`.

## Bottom line

0.4.0 is a large release (151 changed or new files in neuralbench alone). For our Track 1 setup, these are the changes that matter:

1. **Checkpoint selection changes silently.** The image task's `trainer_config.monitor` moves from `val/batch_top5_acc` to `val/batch_inv_norm_rank_mean`. None of our `reve_harness*.yaml` files set `monitor`, so under 0.4.0 `best.ckpt` and EarlyStopping would follow a different metric. Our image-config patch still applies cleanly and does **not** restore the old monitor.
2. **The Xu2025 data source and event table change.** Data now downloads from NEMAR BIDS `nm000134` v1.0.3 instead of HuggingFace, and events come from `*_events.tsv` instead of EDF annotations. The PR #276 collision rule is included verbatim. There is also a new filter that drops rows with `stim_file == n/a`. 0.4.0 would need a fresh download (no NEMAR copy is on disk), and segment counts may differ. Upstream's CHANGELOG says, for the Alljoined/NEMAR and inv-norm-rank changes, that "scores aren't comparable with earlier runs".
3. **The sealed metric is unchanged.** `top5_acc_subject-agg` is still produced by the byte-identical `TestFullRetrievalMetrics` callback. It is no longer the headline metric upstream (`inv_norm_rank_mean` is).

Everything else we rely on is unchanged or opt-in: the split transform, split parameters, ClipLoss, seeds, the EEG preprocessing values, the image target, the REVE wrapper, `utils.py` and the Xu2025 dataset YAML.

## 1. Versions available

| package | installed | on PyPI alongside 0.4.0 |
|---|---|---|
| neuralbench | 0.3.1 | 0.4.0 (pins `neuralfetch~=0.4.0`, `neuralset~=0.4.0`, `neuraltrain~=0.4.0`) |
| neuralfetch | 0.3.1 | 0.4.0 |
| neuralset | 0.3.1 | 0.4.0 |
| neuraltrain | 0.3.1 | 0.4.0 |

The sdist download worked; no wheels were needed. The GitHub v0.4.0 release is dated 10 Oct by hubertjb. Note that `pip download` of an sdist runs the package's build backend to read its metadata. That is build code, not an install.

Hashes are recorded at the end of this report.

## 2. Pristine baseline

I diffed against the **0.3.1 sdists**, not our patched site-packages. To confirm that's the right baseline, I checked the first-generation backups: `model_factory.py.bak`, `callbacks.py.bak`, `defaults/config.yaml.bak`, `tasks/eeg/image/config.yaml.pre-maxjobs`, `datasets/xu202{4,5}alljoined.yaml.bak`, `neuralfetch/studies/xu2025alljoined.py.bak` and `~/main.py.pre-ckpt`. All are byte-identical to the sdist. The later `.bak*` files are intermediate patch states.

neuralset and neuraltrain are installed unpatched. Our patches only touch neuralbench and neuralfetch.

## 3. File-by-file (pristine 0.3.1 → pristine 0.4.0)

| file | changed? | what matters for us |
|---|---|---|
| `tasks/eeg/image/datasets/xu2025alljoined.yaml` | **no** | Same filter query, same `PredefinedSplit` (test = `label=='stim_test'`, val by timeline, ratio 0.2, `valid_random_state: 33`). |
| `tasks/eeg/image/config.yaml` | yes | **monitor → `val/batch_inv_norm_rank_mean`**; metric lists moved from `defaults.metrics` to `neuralbench.metric_configs`. Loss block identical (ClipLoss, `norm_kind: y`, no temperature, not symmetric). Segment window (`start`, `duration: 1.0`) and the 1536-d output are unchanged. |
| `defaults/config.yaml` | yes | The EEG extractor block and `brain_model_config: EEGNet` moved to the new `defaults/eeg/config.yaml`. **Values are identical**: EegExtractor, picks eeg, 120 Hz, filter 0.1–75, notch 50/60, `baseline: null`, RobustScaler, clamp 20, the same channel_positions. `data.seed: 33`, batch size 64, n_epochs, patience and precision are unchanged. |
| `defaults/grid.yaml` | no | Seeds 33/34/35 unchanged. |
| `main.py` | yes | Additions only: `max_neuro_hours_per_epoch` (default None, so a no-op), a `ResetPerStream` callback (only when `data.stream_by` is set), `space_name`, and `DistributedClipLoss` added to a plotting check. `pl.seed_everything(self.seed, workers=True)` is unchanged. |
| `model_factory.py` | yes | A `_infer_neuro_shape` helper (same result for (B, C, T)), a channel-name/width sanity check, and the dummy batch now passes through `on_the_fly_preprocessor` when one is configured (we don't configure one). |
| `callbacks.py` | yes | Adds the new classes `ResetPerStream` and `UnfreezeAtEpoch`. **`TestFullRetrievalMetrics` is byte-identical.** |
| `utils.py` | **no** | |
| `metric_configs.py` (was `defaults/metrics.py`) | yes | Val: `batch_top5_acc` stays; `batch_inv_norm_rank_{mean,median}` added; `batch_{median,mean,std}_rank`, `batch_top1_acc` and `batch_top10_acc` removed. Test: **`top5_acc`, `top5_acc_instance-agg` and `top5_acc_subject-agg` all stay** (still TopkAcc, topk 5) and `top1_acc_subject-agg` stays; rank metrics are replaced by `inv_norm_rank_*`; the `top10_*`, `top1_acc` and `top1_acc_instance-agg` metrics are removed. |
| `pl_module.py` | yes | Metrics are updated per step but logged once at epoch end (`on_validation_epoch_end` / `on_test_epoch_end`). Values are the same for epoch-accumulated metrics; per-step train metric logging is gone. GroupedMetric groups by `stream_id` if present, otherwise by `subject_id` as before. |
| `data.py` | yes | Optional `val/test_batch_size`, `*_shuffle` (defaults match old behaviour), `drop_incomplete` (default False), `stream_by`, and an optional `channel_positions`. Split selection is unchanged. |
| `transforms.py` | yes | **`PredefinedSplit` is byte-identical.** Changes are elsewhere: a SleepOnset random start and a new `AddOnsetEvents`. |
| `neuralfetch/studies/xu2025alljoined.py` | **yes, rewritten** | See §4. |
| neuraltrain `losses.py` | yes | `ClipLoss` is unchanged; only a new `DistributedClipLoss` subclass is added (DDP only). |
| neuraltrain `metrics.py` | yes | `Rank`/`TopkAcc` keep their state as a list instead of concatenating (same values), and similarity is forced to float32 (no effect under our `32-true` precision). Adds `InverseNormalizedRank`. |
| neuraltrain `models/reve.py` | yes | Case-insensitive position-bank lookup and MEG name remapping. **`_ReveWrapper` is unchanged**, so our `_HarnessReveWrapper` subclass still fits. None of our logs contain REVE's "Dropping … channel(s) not resolvable" warning, so all 32 Xu2025 channels already matched exactly and the model build is the same. |
| neuraltrain `models/preprocessor.py` | yes | New `min_temporal_samples` right-zero-pads short windows (upstream's own answer to REVE needing 200 samples). It is opt-in, and our harness wrapper resamples instead. |
| neuralset `extractors/neuro.py` | yes | The band filter moved into `_band_filter` with `picks="all"` (channels are already picked to EEG beforehand, so output is the same) and the same `skip_by_annotation` as MNE's default. **New guard:** it raises if the FIR is longer than the recording. At 256 Hz the 0.1 Hz highpass needs 8,449 samples (33 s); our shortest local recording is 255 s, so it would not trigger. Adds an opt-in `store_dtype` (float16 cache). |
| neuralset `extractors/image.py` | yes | The target is the same (DINOv2-giant, layer 0.6667, mean tokens). The cache backend changed from `MemmapArrayFile` to `MemmapArray`, so existing target caches may not be reused. |
| neuralset `dataloader.py` | yes | Collation goes through the extractor's `collate` (`torch.stack` of rows, equivalent to the old concatenation). |

Full diffs are in `results/version_check/diffs/`.

## 4. Xu2025 loader in 0.4.0

- **Source:** `download.Nemar(study="nm000134", version="1.0.3", exclude=["code/**", "sourcedata/**"])` replaces the HuggingFace download plus `stimuli.zip` extraction. Paths are BIDS (`sub-XX/ses-XX/eeg/sub-XX_ses-XX_task-images_run-XX_eeg.edf`). The subject-8 mislabeled-file workaround is removed, presumably because it's fixed in the BIDS release.
- **Events:** read from `*_events.tsv` (`trial_type` → `label`) instead of parsing the comma-separated EDF annotation `description`. Stimuli are found via the `stim_file` column.
- **Collision fix (PR #276): included.** It is the same lines and comment: `collided = events_df["start"].duplicated(keep=False)`, then those rows are dropped.
- **New in 0.4.0:** the same mask also drops rows whose `stim_file` is n/a (behaviour/debug markers). The collision check runs *before* that filter, so a debug marker sharing an onset with an image would also remove that image.
- Licence string changed from CC-BY-NC-SA-4.0 to CC-BY-NC-ND-4.0. The expected first-timeline event count changed from 1072 to 1021.
- The CHANGELOG states that Xu2024 and Xu2025 now use NEMAR, and that "scores aren't comparable with earlier runs" (said of the Alljoined-1 change and the inv-norm-rank change).

**Split and segments:** the split *code and parameters* are identical. Whether the *result* is identical depends on the NEMAR event tables: the same `stim_train`/`stim_test` labels, the same onsets, and the same surviving rows. That cannot be checked without downloading nm000134 (see the list below).

## 5. Do our patches still apply?

I replayed each patch chain in order on a scratch copy of pristine 0.4.0 (`~/tmp/chain0.4.0`). As a control, the same chain on pristine 0.3.1 reproduces our installed files byte for byte, except `defaults/config.yaml` (see below).

| patch (applied in order) | 0.4.0 result |
|---|---|
| `neuralbench_tasks_eeg_image_config.yaml.diff` | applies cleanly; **leaves the new monitor in place** |
| `…datasets_xu2025alljoined.yaml.diff`, `…xu2024alljoined.yaml.diff` | apply cleanly (files unchanged upstream) |
| `neuralbench_defaults_config.yaml.diff` | applies; hunk 3 (neuro `infra`) at offset −11 with fuzz 2, but it lands on the right block |
| `neuralbench_main.py.diff` → `neuralbench_main_aug1.diff` | apply (offsets only) |
| `neuralbench_model_factory.py.diff` → `model_factory_harness.diff` → `model_factory_aug1.diff` | apply in sequence (one hunk with fuzz 1). Applied alone to pristine 0.4.0, `model_factory_aug1.diff` fails 3/4 hunks, which is expected because it is stacked on the harness patch. |
| `neuralbench_callbacks.py.diff` (identical to `callbacks.py.diff`) | applies (offset +113) |
| `neuralfetch_studies_xu2025alljoined.py.diff` | **FAILS (1/1 hunk)**. It is no longer needed because 0.4.0 has the same rule. It must not be forced in: it targets the old `description`-split code. |

`patches/neuralbench_defaults_config.yaml.diff` is stale. The installed `defaults/config.yaml` also has `trainer_config.limit_train_batches: 6000`, which is not in that diff. On 0.4.0 that setting must be carried over by hand.

"Applies" means `patch` succeeded. I did not import or run the patched 0.4.0 code.

## 6. Changelog / release notes

- **In the sdists:** no CHANGELOG or release notes. The README only lists "NeuralBench-EEG-Core/Full v1.0".
- **GitHub releases** (`facebookresearch/neuroai`): v0.4.0, 10 Oct, about 38 PRs. Relevant entries: #276 "drop ambiguous same-onset markers in Alljoined-1.6M", #279 Alljoined from NEMAR BIDS, #304 REVE MEG channel names, #307 DistributedClipLoss with uneven batch sizes, per-device config overlays, "preprocessing inside the model", LP-FT and attentive presets, and per-epoch caps. No seed or monitor entries.
- **`CHANGELOG.md` on main** (0.4.0 section dated 2026-10-10): retrieval tasks now headline `test/full_retrieval/inv_norm_rank_mean` and select checkpoints on `val/batch_inv_norm_rank_mean` ("not comparable with earlier runs"). Xu2024 and Xu2025 use the NEMAR backend (nm000133 and nm000134). REVE gets `min_temporal_samples`, channel-mapping fixes and public `brain-bzh` checkpoints.

These GitHub summaries came through WebFetch's summariser and are paraphrased, not verbatim.

## Could not verify

- **Xu2025 segment counts and split membership under 0.4.0.** This needs the NEMAR nm000134 download, which I did not fetch. Unknowns: whether `trial_type` uses `stim_train`/`stim_test`, whether NEMAR onsets match the HuggingFace EDF annotations, how many rows the new `stim_file` n/a filter and the collision-before-filter ordering remove, and whether the 64,754-segment / 200-image test set is reproduced.
- **NEMAR EDF channel names and lengths.** The REVE match and the FIR-length guard were checked on the local HuggingFace copy only.
- **Cache reuse.** I did not check whether 0.4.0 computes the same exca cache UIDs for the EEG, image-target or study caches (new fields, `MemmapArray` backend). A full recompute is likely but unconfirmed.
- **Runtime behaviour of patched 0.4.0.** Nothing was imported, trained or evaluated. I checked that patches apply, not that they run (for example, that `model_factory_harness` still lines up with the new dummy-batch code).
- **The full GitHub release-notes text**, beyond the summary above.

## Artifacts

- sdists: `~/tmp/nb040/*.tar.gz` and `~/tmp/nb031/*.tar.gz`
- extracted sources: `~/tmp/x040` and `~/tmp/x031`
- patch replays: `~/tmp/chain0.3.1` and `~/tmp/chain0.4.0`
- diffs: `results/version_check/diffs/` (26 files, including `FILELIST_neuralbench.txt`)

sha256:
```
89b2e5140c5cc6a03247db76d21e8e0ec2c8e36e19a523a23bea33a9e65b18e7  neuralbench-0.4.0.tar.gz
70c4002bdc55f1243c5a0efcf0c19341f1974100266cee7e36a791cb3997da13  neuralfetch-0.4.0.tar.gz
d00ea919b43bae4ca86a022247b3a6d96750aeb48551d06fbf104159fbea7d91  neuralset-0.4.0.tar.gz
bc22c3730920fa4dc2423be78b39bf5e758e5b881aba7ae31abb15add26d1098  neuraltrain-0.4.0.tar.gz
98f21faaec13990fc91dd1ebb65702f42ffff2064efa570e9986fada0d03ee50  neuralbench-0.3.1.tar.gz
7ebf939bb8d1db97029d21ba75063e0030eadbea8c99cdc90c10d36a1ecae249  neuralfetch-0.3.1.tar.gz
722ad370ed19d774f48097be147f79a5425c247c922a2b8d1f75fbf875ca3e38  neuralset-0.3.1.tar.gz
94c2689a12300dc895d32af1e2fc7298d26b531edaa2790224f39a6b821a613a  neuraltrain-0.3.1.tar.gz
```
