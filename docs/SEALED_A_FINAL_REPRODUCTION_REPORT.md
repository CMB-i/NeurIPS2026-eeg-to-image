# SEALED-A s33 reproduction report

## Executive verdict: Cache and split verified; waiting for fresh Remote SSH preflight

The actual audit runtime import, collision-filter loader, isolated event cache, cache read-only behavior, and historical split checks passed. Existing shared caches are unchanged. Training was not submitted, as requested. The remaining preflight item is a fresh Slurm controller, A100 allocation, and duplicate-job check from the normal VS Code Remote SSH terminal; Slurm RPC calls from this Codex sandbox are denied.

## Source inventory and provenance

| Source | SHA-256 | Provenance finding |
|---|---|---|
| `neurips_repo_for_krithi.tar.gz` | `f555337552a48db59d5813a57a828196de9e3280f07ecacdb69c0da692fa66fc` | SEALED retrain docs, experiment registry, patch snapshots and model YAMLs. |
| `sealedA_s33_original_config.yaml` | `cc8ca17027c3ace1cf3032b4e4b423c9e7d958ebefbad25e96aab35c314de28f` | Original resolved training configuration used for parity comparison. |
| `sealedA_s33_v3_submission.zip` | `2bf85b37d40d6fbbdcc6b424c546fe603be7bccf7a078354c1fb41611ab9cec7` | Submission bundle; not a training source archive. Its `weights.pt` hash is recorded above. |

Four previously prepared diffs and hashes: `neuralbench_main.py.diff` `56697350654abd3ad08b497eb8ab96547fc47cb6160dac040c339adb5dbaa07c`; `neuralbench_model_factory.py.diff` `0d58f3e9217b0dbe920978b9ecaa711ffeac1b33d68e8d802eb3688732d60c76`; `neuralbench_defaults_config.yaml.diff` `17e6177758a267c904776329874ba9819e300d20c8b3c63274cea57b71daca8a`; `neuralbench_tasks_eeg_image_config.yaml.diff` `cecd5b969f9e5a0a05a4db52f2640760512e39b49f789bd6d76854b1873feb2c`. These are in addition to the callback and Xu2025 loader snapshots documented below.

## Source identity and environment

The source archives and their checksums are recorded in `audit_runs/sealedA_s33_master/MASTER_LOG.md`. Repository documentation and registry identify SEALED-A s33 as job 25919, UID suffix `923-d69579ce`, model `reve_harness_sealed_a`, seed 33, and training on `stim_train` from all 20 subjects. The SEALED-A model YAML SHA-256 is `d9f0bde19a88b04d2753a0b1570d51c38f9a361fe4cec4c73cd8c9bcbf516ffe`. The v3 archive is an exported submission bundle, not an alternative training recipe. Its `weights.pt` hash is `9ad463391eaef5d512ac3d3fe694061c8befb30e396a8fdc8a1f340771c7fa9c`.

The audit clone is `.audit_envs/eeg2img_audit` (Python 3.12.14; NeuralBench, neuralfetch, neuralset, neuraltrain 0.3.1; exca 0.5.29 per existing package records). The original `neuralbench` environment remains unchanged.

## Callback and loader reconciliation

The four previously applied NeuralBench diffs (main, model factory, defaults config, EEG image task config) remain snapshot-matched. SEALED source docs additionally identify the historical callback snapshot and collision-filter loader.

- `neuralbench/callbacks.py` was backed up and replaced in the audit clone with the documented snapshot. Final SHA-256 `1df85cc2c43e6d410f44fa9d94552ddf2e06c1cc0bae03243434a67ae1563551`. It skips seven of every eight `_collate_outputs` calls and logs subject coverage. `TestFullRetrievalMetrics` is constructed with `eval_val=False`, so this subsamples test full-retrieval metrics only; it does not change validation, training, or checkpoint selection.
- `neuralfetch/studies/xu2025alljoined.py` was backed up and replaced with the documented snapshot, SHA-256 `4bb541d36bcfd003cb75a577ec57a854290f9a44d6d56be2581b1b235326d9da`. It drops all annotation rows with duplicated onset within a recording before parsing labels. This changes selected training/test rows and is required by the historical recipe.

Backups and before/after original-environment hashes are preserved in `audit_runs/sealedA_s33_master/backups/`.

## Resolved configuration parity

The registered model config was resolved and validated as a NeuralBench `Experiment`, with no `--dataset` overlay. The resolved snapshot is `audit_runs/sealedA_s33_master/SEALED_A_RESOLVED_CONFIG.json`. Training-identity checks against the supplied resolved config pass; list/tuple representations for filter and baseline values were normalized. Only storage/infrastructure paths differ.

Verified settings: Xu2025Alljoined; all `stim_train`; `stim_test` for subjects 9/12/15/18; PredefinedSplit by timeline; validation ratio 0.1 and random state 33; 120 Hz; 0.1–75 Hz filter; 50/60 Hz notch; 0.0–0.2 s baseline; RobustScaler; clamp 20; epoch −0.2 to 0.8 s; NtReve with `brain-bzh/reve-base`; 1536 output; DINOv2-giant at layer 0.6667 with mean layer/token aggregation, image size 518, target batch 8; mean downstream aggregation; linear probe; LoRA `to_qkv` / `to_out`; no channel adapter/preprocessor; seed 33; 5 epochs; 6,000 batch cap; ClipLoss (mean reduction, y norm, fixed temperature, asymmetric); AdamW 1e-4 / weight decay 0.05; OneCycleLR max LR 1e-4 / `pct_start` 0.1 / cosine / step interval; monitor `val/batch_top5_acc` max; patience 5; precision 32-true; clip 1.0; checkpoint deletion disabled.

The dedicated config points SAVE_DIR to `audit_runs/sealedA_s33`, an existing empty directory created during config initialization. The audit wrapper was updated to accept only an empty fresh directory and still refuses any non-empty output root. `bash -n` passes. The prepared invocation has no `--dataset` or `--force`.

## Data, split, cache, and weights

The local annotation scan read all 1,520 expected recordings. Its output matches `results/prep_sealed1/collisions.csv` byte-for-byte (SHA-256 `6ea8cd14cb113d2fddd503d13b75068ca72caec1b7e46d9ac625c306a60d8f2158`): 306 `stim_train` and 63 `stim_test` rows are dropped overall. In test subjects 9/12/15/18, 2 collisions are removed, leaving 64,754 test events. All selected image files exist.

The saved historical dry-run `results/prep_sealed1/sealed_dryrun.json` records the target split: 1,197,566 train, 138,050 validation, and 64,754 test segments; all 20 subjects are in train/validation and subjects 9/12/15/18 are in test. This is historical dry-run evidence, not a fresh split from the current cache.

Read-only cache inventory found 1,520 timeline keys, 1,520 Xu2025 120 Hz EEG extractor keys, and DINOv2 cache hits for all 16,740 selected image references (zero misses after NeuralSet relative-path normalization). Local REVE and DINOv2 `model.safetensors` files exist (276,773,456 bytes and 4,546,005,432 bytes). The cache inventory is saved in `audit_runs/sealedA_s33_master/cache_inventory.json`.

**The shared event caches remain stale and untouched.** Runtime inspection found the study-level aggregate cache could short-circuit the per-timeline loader. The audit configuration now bypasses that aggregate (`source.infra: null`) and writes only timeline events to `audit_runs/sealedA_s33_cache`. The existing shared Xu2025 study, EEG and DINO stores were not added to, overwritten, or deleted. Before/after inventory compared 4,725 files: no additions, removals, size/mtime changes, or changed hashes (the 28 GB EEG store was verified by per-file size/mtime inventory; study and DINO contents were SHA-256 checked). Evidence is in `shared_cache_before.json` and `shared_cache_after.json`.

The actual imported loader is `.audit_envs/eeg2img_audit/lib/python3.12/site-packages/neuralfetch/studies/xu2025alljoined.py` (SHA-256 `4bb541d36bcfd003cb75a577ec57a854290f9a44d6d56be2581b1b235326d9da`). Runtime checks confirmed the Python executable, NeuralBench module, and loader all resolve inside `.audit_envs/eeg2img_audit`, with no original NeuralBench environment on `sys.path`. The configured experiment uses `Xu2025Alljoined`; the loader removes all duplicate `start` rows before label parsing.

The installed audit `exca` backend wrote config metadata during a read-only miss, so the audit clone was patched to use non-writing config checks for read-only misses. Isolated Step and Map probes both raised on a missing cache with zero computed calls and zero files written. Backups and hashes for the two backend files are preserved under `audit_runs/sealedA_s33_master/backups/`.

The isolated timeline cache contains 1,520 valid Parquet entries. A zero-byte temp file from an interrupted first preparation was preserved and is explicitly recorded. Across all 1,520 recordings, retained selected event counts match the historical collision CSV exactly (zero per-recording mismatches), and the resulting table has zero duplicate-onset image rows. Train/validation/test counts are **1,197,566 / 138,050 / 64,754**. Subject lists, recording counts, and unique-image counts match the historical dry-run for every split; train/validation contain all 20 subjects and test contains exactly 9, 12, 15, 18. The historical dry-run contains no per-event identity list, so event identities could not be compared row-by-row; current per-split identity SHA-256 hashes are recorded in `sealedA_timeline_verification.json`. No EEG feature or DINOv2 target extraction was invoked.

## Original checkpoint search

The historical checkpoint hash is `47fd1c69e1c1be24eca7e0435585422920fc3a071405eeaa7e82437baee70114`. It was not found. The current-account `neuralbench_storage` and `audit_backups` directories are absent. Historical `/dgxa_home/se24ucse119/neuralbench_storage/{cache,save}` paths are absent or inaccessible in this context. Searches under current `neuralbench_results`, `protected_checkpoints`, `REVE-Xu2025_backup`, and project results found no `d69579ce` or job 25919 path. No artifact was moved or modified.

## Slurm and training status

The latest user-provided Remote SSH output reported Slurmctld **UP**, `dgxa` **MIXED** with one of two `a100_3g.20gb` slices unallocated, and an empty user queue. Pending job `40050_[0%3]` belonged to `se25uari118` and was unrelated. A fresh recheck from this Codex sandbox failed with `Operation not permitted` for `scontrol`, `sinfo`, and `squeue`; this does not establish that Slurm is down. Because the cache verification took time, the earlier allocation and queue output needs refreshing before submission. No job was submitted or job ID created.

Training completion: **not run**. No new checkpoint hash or score exists. Historical 1/8 test-subset subject-aggregated Top-5 is **0.2637**; the handover gives full-test subject-aggregated Top-5 **0.3638**. Neither was recalculated. These are different evaluation scopes.

## Remaining preflight item

From the normal VS Code Remote SSH terminal, please refresh `scontrol ping`, `sinfo -N -p gpu_student -o '%N %T %G'`, and `squeue -u "$USER" -o '%i %u %T %N %j %a'`, then share the output. I will not submit this job in this task. The exact prepared command, once that check is reviewed, remains:

```bash
NB_SEED=33 sbatch --nodelist=dgxa --gres=gpu:a100_3g.20gb:1 \
  slurm/nb_sealedA_s33_audit.sbatch eeg image \
  -m reve_harness_sealed_a --retry
```

It contains neither `--dataset` nor `--force`. Checkpoint policy remains `save_top_k=1`, weights-only, no `last` checkpoint, monitor `val/batch_top5_acc` in max mode, and `delete_checkpoints_on_exit=false`.


