# NeuralBench 0.3.1 → 0.4.0 patch-port verdict

**Audit date:** 2026-11-15  
**Final recommendation:** **Insufficient evidence**  
**Scope:** source comparison and safe CPU checks only. No environment/package changes, training, GPU jobs, data downloads, submissions, commits, or registry edits were made.

## 1. Executive summary

The sealed pipeline changes are understandable and mostly have clear 0.4.0 adaptation paths, but the full port cannot yet be called safe:

1. The request refers to seven `main.py` variants. This checkout contains only two `main.py` patch diffs, one current snapshot, and one upstream-version diff. The other four requested variants and their associations are absent from the team repository and its Git history.
2. The active `neuralbench` environment is pristine 0.3.1 for the four NeuralBench packages. The team’s modified files are snapshots in `patches/`; they are **not** the files currently installed in this environment. In particular, the live REVE factory has no harness wrapper, and live `main.py` still deletes checkpoints by default.
3. The 0.4.0 EEG-image task moved its metrics imports. Loading the team’s copied 0.3 task YAML against 0.4.0 fails with a YAML `ConstructorError` because `neuralbench.defaults.metrics` no longer exists (underlying `ModuleNotFoundError`). The sealed YAML’s explicit `val/batch_top5_acc` override itself is valid and wins over the 0.4.0 task default when the model overlay is applied.
4. The 0.4.0 Xu2025 loader reads NEMAR BIDS events rather than the HuggingFace EDF annotations used by the 0.3.1 recipe. The duplicate-onset rule exists upstream, but 0.4.0 applies it before removing non-image markers. Exact surviving rows, split membership, cache reuse, and trained checkpoint parity remain unverified.
5. The 0.4.0 source imports successfully in an isolated source path, and CPU checks validate the monitor override, metric name, 1536 output configuration, checkpoint utility behavior, and v3 channel-name policy. They do not run a patched 0.4.0 training/evaluation model or establish Xu2025 data parity.

The immediate implementation guidance is to rebase the harness preprocessing wrapper onto the 0.4.0 `model_factory.py`, preserve checkpoint files with a run-specific `delete_checkpoints_on_exit: false`, carry the five-epoch/6000-batch budget explicitly, and update metric import paths. Keep the explicit `val/batch_top5_acc` monitor. Do not replay old files wholesale or apply the AUG-1 route to the sealed recipe.

## 2. Environment inventory

The shell’s `python` command is not on `PATH`; the environment executable was inspected directly.

| Item | Observed value |
|---|---|
| Executable | `/dgxa_home/se24ucse099/miniconda3/envs/neuralbench/bin/python` |
| Python | 3.12.14 |
| `CONDA_DEFAULT_ENV` | unset in this shell; executable is inside `envs/neuralbench` |
| neuralbench | 0.3.1 |
| neuralfetch | 0.3.1 |
| neuralset | 0.3.1 |
| neuraltrain | 0.3.1 |
| exca | 0.5.29 |
| Package location | `/dgxa_home/se24ucse099/miniconda3/envs/neuralbench/lib/python3.12/site-packages` |

Pristine source was recovered from the NeuralBench 0.3.1 wheel (`sha256 49841aae67a0339d51b556cc9e91394f27ea9997498096d3af6ac71c8766fcba`). The live installed `main.py`, `model_factory.py`, `defaults/config.yaml`, and `tasks/eeg/image/config.yaml` each compare byte-for-byte with the corresponding files in that wheel. Therefore, the active environment is **not** the modified 0.3.1 team environment described in some repository notes. The team-modified implementations are represented by patch snapshots and diffs, not live installed files here.

For the 0.4.0 comparison, read-only wheels were downloaded and unpacked under `/tmp/nb040`; nothing was installed. SHA-256 values:

| Wheel | SHA-256 |
|---|---|
| neuralbench 0.4.0 | `4fa91696917d2c1c70ad5b519d710dd467ec060c281f391170fe64552ecec9db` |
| neuraltrain 0.4.0 | `e0f235070b31c7f0494f10d739e6291a42f40bddedfe04ec5e110b1512e158c2` |
| neuralfetch 0.4.0 | `3452746f886ff308b19ac2ff5ebf880a460fd95ece23d51856ceeb87ee8622f9` |
| neuralset 0.4.0 | `36bc36856ac9a0bb423e38f3dc5e0023f416391a233cd55c3ee4f47962d9605a` |

## 3. Repository and Git inventory

| Repository | Root | Branch / commit | Worktree |
|---|---|---|---|
| Competition starter kit | `/dgxa_home/se24ucse099/2026-competition` | `main`, `e13d73daed233ee7ad868b01545e94dbe7b08b08` | Existing untracked inspection/test scripts; left untouched |
| Team experiments | `/dgxa_home/se24ucse099/NeurIPS2026-eeg-to-image` | `main`, `484eb0acded6b252bcc4b0225a6bfb67a8401c31` | Clean before this report |

The team repository has `origin` set to `https://github.com/CMB-i/NeurIPS2026-eeg-to-image.git`. The competition repository has `origin` set to `https://github.com/neural-interfaces26/2026-competition.git`. No branch, commit, or existing source file was changed.

Files examined include `patches/`, `slurm/`, `experiments/registry.csv`, `docs/SEALED_RETRAIN.md`, relevant `reve_harness*.yaml` files, `results/version_check/REPORT.md`, `results/version_check/PACKAGE_DIFF.md`, and `results/version_check/diffs/`. `claude/COMPETITION_REFERENCE.md` is absent.

## 4. Patch inventory and `main.py` associations

### Actual `main.py` artifacts found

| Artifact | What it contains | Experiment association | Port relevance |
|---|---|---|---|
| `patches/neuralbench_main.py.diff` | Sets `delete_checkpoints_on_exit` from `True` to `False`; also routes `dummy.harness_aug` into the factory. | Shared harness-era patch. The checkpoint-retention behavior is needed by sealed runs. The augmentation argument is only active when a config sets `dummy.harness_aug`. | Retention: **ADAPT** to a run-scoped 0.4 config value. Augmentation routing: **SKIP** for sealed. |
| `patches/neuralbench_main_aug1.diff` | Adds the same `harness_aug` call-site argument relative to an intermediate main file. It is an incremental AUG-1 change, not an independent full main implementation. | `AUG-1` (`reve_harness_aug1`, seeds 33/34/35). Registry reports the variant was dropped; its full-test subject-aggregated mean was 0.1733 versus 0.1888 for the cited SHO-H comparison. | **SKIP** for the sealed recipe. If reviving AUG-1, adapt its call site to the 0.4 factory signature. |
| `patches/current_neuralbench_main.py` | Final team snapshot: checkpoint retention plus optional AUG-1 argument. | Represents the modified 0.3.1 endpoint. Sealed config leaves `harness_aug` unset, so only checkpoint retention affects that run. | Use as evidence, not as a wholesale replacement for 0.4 `main.py`. |
| `results/version_check/diffs/nb_main.py.diff` | Upstream 0.3.1-to-0.4.0 source delta, not a team patch. | Framework comparison only. | Do not count as an experiment variant. |

There are **not seven** team `main.py` variants in the current `patches/` tree or available Git history. Four requested artifacts are missing, so their contents and associations are **BLOCKED**. I did not invent associations for them.

### Sealed pipeline association

`docs/SEALED_RETRAIN.md`, the registry, and `patches/reve_harness_sealed_final.yaml` associate the sealed pipeline with `NtReve` plus the custom `_HarnessReveWrapper`, using Xu2025 `stim_train` from all 20 subjects and a held-out `stim_test` slice. The final YAML sets `trainer_config.monitor: val/batch_top5_acc` and is run without a dataset overlay. The registry says `SEALED-FINAL-s33` was stopped before queueing because its resolved 0.3.1 config duplicated the existing SEALED-A-s33 UID. No 0.4.0 training job was started.

The AUG-1 main/factory changes are not part of the final sealed recipe. The experiment registry records AUG-1 as dropped; do not transfer its train-time dropout/shift/noise behavior into the sealed model.

### Other patch files

The directory also contains the full team snapshots (`current_neuralbench_model_factory.py`, `current_neuralbench_defaults_config.yaml`, and `current_neuralbench_tasks_eeg_image_config.yaml`), the full `patches/model_factory.py` snapshot, staged factory diffs (`neuralbench_model_factory.py.diff`, `model_factory_harness.diff`, `model_factory_aug1.diff`), defaults/task diffs, dataset YAML diffs, and a neuralfetch loader snapshot/diff. `model_factory_aug1.diff` depends on the harness wrapper patch and is not a standalone patch. `patches/neuralbench_defaults_config.yaml.diff` includes the `limit_train_batches: 6000` change; the full team snapshot also has that cap.

## 5. File-by-file comparison and classifications

Classifications apply to the *modifications*, not to every upstream feature in the release.

| Component / modification | 0.3.1 team behavior | 0.4.0 source behavior | Class / required action / risk |
|---|---|---|---|
| `model_factory.py`: custom REVE harness preprocessing | For `NtReve` with input length other than 200, wraps `_ReveWrapper`; linearly interpolates time to 200, then per-window/per-channel population z-score, clamps at 15, and keeps state-dict keys stable. It reloads a pretrained checkpoint after the downstream wrapper is formed. | 0.4 retains `NtReve` and `_ReveWrapper` but adds preprocessor support and a native opt-in `min_temporal_samples` zero-pad. Padding is not equivalent to the team’s interpolation + z-score + clamp. The 0.4 factory also changed neuro-shape inference and passes a configured preprocessor through dummy model initialization. | **ADAPT.** Rebase only the custom wrapper onto the 0.4 factory and verify initialization, wrapper order, checkpoint keys, and output shape. Do not replace interpolation with `min_temporal_samples` padding. A direct file copy would discard 0.4 factory fixes; leaving it unported would train REVE on 120 samples without the required wrapper. |
| `model_factory.py`: model registration and construction | No team model registration or new model class is present; the patch modifies factory construction for `NtReve`. | `NtReve` remains an upstream config type and `reve` YAML is registered. Model YAML discovery remains the registration path for custom experiment names. | **ALREADY FIXED** for upstream `NtReve` construction. Keep the team model YAML as a separate model config; the factory patch itself does not register it. |
| `main.py`: retain best checkpoint | Team changes `delete_checkpoints_on_exit` default to false so `best.ckpt` remains available for export. | 0.4 still defaults this field to true, and `_cleanup` unlinks the best checkpoint when true. Checkpoint callback still selects `best` using `trainer_config.monitor`. | **ADAPT.** Set `delete_checkpoints_on_exit: false` in the sealed model YAML (run scope) rather than changing the global 0.4 default. Otherwise the trained checkpoint is deleted after evaluation and export/reload cannot use it. |
| `main.py` / factory: AUG-1 `harness_aug` route | Main passes `dummy.harness_aug`; factory applies channel dropout, circular shift, and noise in train mode only. | 0.4 `Experiment` retains `dummy`, but factory signature has no `harness_aug` argument. | **SKIP** for sealed; registry verdict for AUG-1 is DROP. If this experiment is separately revived, **ADAPT** both factory and call site, then rerun its behavioral checks. |
| `defaults/config.yaml`: recipe schedule | Team snapshot sets 5 epochs and `limit_train_batches: 6000`; it also changes memory/CPU/cache defaults for the DGX. | 0.4 keeps `TrainerConfig.n_epochs` and `limit_train_batches`, but EEG signal defaults moved from `defaults/config.yaml` to `defaults/eeg/config.yaml`. Generic 0.4 defaults are 40 epochs and no train-batch cap. | **ADAPT.** Carry 5 epochs and 6000 batches explicitly in the sealed model config; map only needed DGX resource settings onto the new defaults layout. Do not replace the whole defaults file. Without the schedule override, run length and OneCycle schedule change substantially. |
| `tasks/eeg/image/config.yaml`: metric imports | Team snapshot imports `neuralbench.defaults.metrics.*`; task patch also adds timeline `max_jobs: 1` and DINO target `batch_size: 8`. | 0.4 renamed the module to `neuralbench.metric_configs`. The DINO target remains 1536-dimensional; monitor default is now `val/batch_inv_norm_rank_mean`. | **ADAPT.** Start from the 0.4 task config, change the two metric import paths, and reapply only needed loader/target settings. Loading the copied 0.3 YAML fails at the removed metrics module. |
| Sealed explicit checkpoint monitor | Final model YAML explicitly sets `val/batch_top5_acc`. | 0.4 merges task config first and model config afterward; `trainer_config.monitor` is a valid `TrainerConfig` field. `batch_top5_acc` remains in `retrieval_metrics`; both EarlyStopping and ModelCheckpoint read the same monitor/mode fields. | **ALREADY FIXED** by the explicit override. A 0.4 config merge check confirmed monitor `val/batch_top5_acc`, mode `max`, and accepted `TrainerConfig`. Keep it explicit; do not silently substitute the 0.4 default. |
| 1536 output and image target | Task config sets `brain_model_output_size: 1536`; DINOv2-Giant target. | 0.4 EEG-image task still sets 1536 and uses DINOv2-Giant. | **ALREADY FIXED** in task source; retain it in the assembled config. Actual model output inference was not rerun with the sealed checkpoint. |
| Full-retrieval metric | Team uses subject-aggregated retrieval metric for selection/reporting. | 0.4 still defines `top5_acc`, `top5_acc_instance-agg`, and `top5_acc_subject-agg`; full-retrieval aggregation code still groups subject-aggregated predictions by subject before scoring. | **ALREADY FIXED.** `test/full_retrieval/top5_acc_subject-agg` remains available. It is distinct from batch validation Top-5 and pooled single-trial Top-5. |
| `neuralfetch` same-onset collision patch | Drops duplicate onset rows in team’s HuggingFace/EDF event table. | 0.4 already drops same-onset rows in NEMAR `*_events.tsv`; it computes collisions before dropping rows with missing `stim_file`. | **ALREADY FIXED** as a collision rule, with an unresolved semantic risk: provider, event table, and filter order changed. Do not force the old patch onto the new loader. Compare counts/splits before treating data as equivalent. |

## 6. Checkpoint monitor and evaluation semantics

The 0.4.0 EEG-image default is `val/batch_inv_norm_rank_mean`. The sealed YAML’s explicit value overrides it because 0.4 config assembly overlays the model YAML after the task YAML. The checked configuration resolves to:

```text
trainer_config.monitor = val/batch_top5_acc
trainer_config.mode = max
brain_model_output_size = 1536
```

`batch_top5_acc` exists in the 0.4 validation retrieval metric list. It is a **batch-level validation metric** used for checkpoint selection here. It is not the selection metric for the competition.

The 0.4 full-retrieval list still includes:

- `test/full_retrieval/top5_acc`: pooled, per-trial full-gallery Top-5.
- `test/full_retrieval/top5_acc_instance-agg`: averages predictions per image across instances.
- `test/full_retrieval/top5_acc_subject-agg`: aggregates repeated image predictions within each subject, then scores and averages over subjects.

Thus the required subject-aggregated metric remains supported. The team’s chosen `top5_acc_subject-agg` does not disappear just because 0.4 changes the headline rank metric.

## 7. 0.4.0 investigation leads

| Release change | Relevance |
|---|---|
| Unvalidated tasks get sklearn baselines | **SKIP**; sealed `eeg image` is a validated task. |
| `fmri_mlp` task-specific heads/temporal lengths | **SKIP**; unrelated to EEG. |
| Per-device defaults and metric path move | **ADAPT**; affects the copied defaults/task config. |
| Uneven-rank `DistributedClipLoss` batches | **SKIP** for the recorded one-GPU recipe. Revisit only if the port changes to multi-rank DDP. |
| `--space` representation argument | **SKIP**; EEG image has no configured space variants in the inspected source, and the pipeline does not use `--space`. |
| REVE channel mapping changes | **ALREADY FIXED** upstream for case-insensitive bank lookup and MEG/KIT/CTF name variants. The team’s Emotiv channel-selection policy is a separate submission-side concern. |
| `min_temporal_samples` short-window padding | **NOT EQUIVALENT** to the team wrapper’s interpolation/z-score/clamp. Preserve the team behavior through an adapted wrapper. |
| LP-FT and attentive-pooling presets | **SKIP** for the sealed `finetune_mean` recipe. AUG-1 was dropped; no attentive head is being screened in this task. |

## 8. Submission interface and channel behavior

The sealed artifact referenced by the repository is `submission/submission_v3.py` (and its recorded zip), which exposes `Solver(CompetSolver)`, `load_model(meta)`, and `predict(X)`. It returns raw `(batch, 1536)` embeddings and keeps no cross-call accumulated statistics. The older `submission/submission.py` in this checkout is stricter: it errors on any missing channel and does not implement the requested 1–4 channel zero-fill. Do not package that older file in place of v3.

The v3 implementation uses `meta["ch_names"]`, exact matching first, casefold fallback with warning, zero-fills up to four missing trained channels, errors for five or more, and errors on normalized/casefold collisions. It does not L2-normalize predictions before returning them. Existing repository evidence records that normalizing before aggregation lowered subject-aggregated mean by about 0.0063, so that behavior should remain unchanged.

The direct channel-policy CPU check in this audit passed for exact match, `Afz`→`AFz` casefold, one-to-four missing channels, five missing channels, and a casefold collision. A real-weight batch-size-one inference was not rerun because the referenced weights are not present at the checked workspace paths. A prior CPU record in `results/version_check/solver_v3_stated_input.log` reports `(1, 1536)` float32 finite output; the paired `results/version_check/REPORT.md` records B=1/3/64 behavior and repeat-call determinism. That is historical evidence, not a new 0.4.0 integration test.

## 9. CPU-only checks

No packages were installed. 0.4 package imports below used the extracted 0.4.0 NeuralBench/neuraltrain/neuralfetch/neuralset source paths with the already installed Python dependencies; they do not represent a clean 0.4 environment.

| Check | Command / environment | Result |
|---|---|---|
| Active versions and package paths | `/dgxa_home/se24ucse099/miniconda3/envs/neuralbench/bin/python /tmp/nb040/audit_inventory.py` | **PASS.** Python 3.12.14; four neural packages 0.3.1; exca 0.5.29; package path recorded above. |
| Pristine 0.3.1 source recovery | `pip download --no-deps neuralbench==0.3.1 --dest /tmp/nb040`; then `cmp -s` between each of `/tmp/nb040/v031/neuralbench/{main.py,model_factory.py,defaults/config.yaml,tasks/eeg/image/config.yaml}` and the same relative files under the active `site-packages/neuralbench/` | **PASS.** All four active files byte-match pristine 0.3.1. |
| Active 0.3.1 factory/main imports, REVE model registry, batch metric | `/dgxa_home/se24ucse099/miniconda3/envs/neuralbench/bin/python /tmp/nb040/audit_active_check.py` | **PASS.** `reve` YAML is registered and `batch_top5_acc` exists. This tests the pristine active package, not team patches. |
| 0.4 `main.py` and factory imports / REVE registration, config merge and monitor override | `/dgxa_home/se24ucse099/miniconda3/envs/neuralbench/bin/python /tmp/nb040/audit_040_check.py`; script prepends all four extracted 0.4 source trees. The sealed model YAML's `!include` is replaced by `{}` in a temp copy because its include is relative to an installed models directory. | **PASS.** Imports succeed; `NtReve` and `reve` YAML are present; monitor resolves to `val/batch_top5_acc`, mode `max`; metric exists; output size is 1536; `TrainerConfig` accepts it. No model was built. |
| Copied team image-task YAML under 0.4 | `/dgxa_home/se24ucse099/miniconda3/envs/neuralbench/bin/python /tmp/nb040/audit_team_yaml_040_failure.py` | **FAIL (expected port defect).** PyYAML raises `ConstructorError: cannot find module 'neuralbench.defaults.metrics' (No module named 'neuralbench.defaults.metrics')`; update imports to `neuralbench.metric_configs`. |
| Submission channel matching and toy checkpoint save/reload | `/dgxa_home/se24ucse099/miniconda3/envs/neuralbench/bin/python /tmp/nb040/audit_channel_checkpoint_check.py` | **PASS.** Exact/casefold behavior, 1–4 missing zero-fill, ≥5 missing error, collision error, toy checkpoint state reload, and toy batch-one execution passed. Not the REVE checkpoint. |
| Batch-size-one actual REVE inference | Prior recorded command: `python -I results/version_check/solver_v3_stated_input.py --submission-dir ~/submission_sealedA_s33_v3 --kit ~/tmp/kit`; source `results/version_check/solver_v3_stated_input.py`, log `results/version_check/solver_v3_stated_input.log` | **PASS historically; NOT RERUN.** Recorded `(1, 1536)` float32 finite output. Model weights are not present at `/dgxa_home/se24ucse099/submission_sealedA_s33_v3/weights.pt` or `/dgxa_home/se24ucse099/adi_sub/sealedA_s33_load.pt` now. |
| Patched 0.4 model build/train/evaluate and real checkpoint save/reload | Would require reapplying code changes and a complete model/data fixture | **NOT RUN.** No package/environment modification or dataset download was allowed; no isolated 0.4 end-to-end test environment was created. |

## 10. Remaining uncertainties and risks

- Four of the seven `main.py` artifacts named in the task are not present in the available repository/history.
- Active 0.3.1 is pristine; team snapshot checksums differ from live files. Any prior result that depends on patched code cannot be reproduced by invoking the current active environment as-is.
- 0.4.0 changes Xu2025 from HuggingFace EDF annotations to NEMAR BIDS `*_events.tsv`, drops rows with missing `stim_file`, and checks collisions before that filter. The number and identity of removed rows may change. Dataset download was deliberately not started.
- Exact 0.4 `stim_train`/`stim_test` labels, timeline counts, 64,754 test segments, 200-image gallery, split membership, and cached event identity were not verified.
- The 0.4 model factory was imported but not exercised with the REVE checkpoint. Wrapper/state-dict compatibility is supported by matching constructor shape and source signatures, but remains unproven at runtime.
- `delete_checkpoints_on_exit` must be disabled for the sealed run; 0.4 otherwise removes `best.ckpt` during cleanup.
- DINO target cache backend and exca UID reuse may differ. No cache or result was modified.
- The checked-in team `submission.py` is not the v3 channel-tolerant implementation. Packaging must use the v3 file that matches the recorded sealed artifact.

## 11. Final recommendation and next steps

**Recommendation: Insufficient evidence.** Source inspection establishes that the explicit checkpoint monitor is valid, subject-aggregated full retrieval survives, the main model patch can be rebased, and the obsolete collision patch should not be forced onto 0.4.0. It does not establish a complete safe port because required main variants are missing, the live environment is unpatched, the copied task YAML currently fails under 0.4, and the new Xu2025 data loader’s split parity is unknown.

Before calling the port safe:

1. Recover the missing four `main.py` variants or formally identify them as unavailable; associate each against registry/config history.
2. Build a reviewable isolated 0.4.0 patch set from the 0.4 source: rebase the harness wrapper, set `delete_checkpoints_on_exit: false`, preserve 5 epochs and 6000 train batches, and fix task metric import paths.
3. Run CPU-only imports/config/schema checks against the fully patched source, including actual model-factory construction with a small fixture and a checkpoint save/reload smoke test.
4. With authorization for the relevant data access and compute, compare Xu2025 event counts and split membership under the NEMAR loader before comparing scores or claiming reproduction.
5. Keep the sealed monitor explicit and package `submission_v3.py`; retain raw embeddings and the documented channel fallback behavior.

No future GPU experiments, the `ct` seed recovery, full-test reevaluation, attention-pooling screen, packaging benchmark, or Codabench upload was started.
