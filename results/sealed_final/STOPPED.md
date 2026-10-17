# SEALED-FINAL-s33: not queued

2026-10-15. No job was submitted. Step 3's condition "uid must not exist" failed.

## Why

Adding `trainer_config.monitor: val/batch_top5_acc` to `reve_harness_sealed_a.yaml` does not change the resolved config under neuralbench 0.3.1. The installed image task config already sets the same value (`tasks/eeg/image/config.yaml:44`), so the explicit key is a no-op on 0.3.1.

The resolved config is therefore identical, and so is the exca uid: `seed=33,…923-d69579ce`, the same as SEALED-A-s33 (job 25919). That folder exists and holds the original run (`best.ckpt` from Oct 7 01:48, sha256 `47fd1c69…0114`):

```
reve_harness_sealed_a:     uid seed=33,task_name=image,...923-d69579ce  exists: True  monitor='val/batch_top5_acc' mode='max'
reve_harness_sealed_final: uid seed=33,task_name=image,...923-d69579ce  exists: True  monitor='val/batch_top5_acc' mode='max'
flat keys: sealed_a 803, sealed_final 803; differing keys: 0
```
(`dryrun.log`)

```
config.yaml: 963 keys as run, 963 rebuilt (sealed_final); differing: 1 ['data.target.device']
uid.yaml:    748 keys as run, 748 rebuilt (sealed_final); differing: 0 []
```
(`dump_compare.log`; `data.target.device` is `cuda` in the GPU run and auto-resolves to `cpu` on the login node, and it is not part of the uid.)

Queuing `neuralbench eeg image -m reve_harness_sealed_final --retry` would therefore not train anything. exca's `retry` mode returns the cached result unless it is an error (`exca/task.py`, `mode` docstring). `--force` would recompute into the same folder and overwrite the original SEALED-A-s33 checkpoint. Neither tests reproduction.

## What this does show

- On 0.3.1, `reve_harness_sealed_final` *is* SEALED-A-s33. It has the same uid and the same uid config (748/748 keys), so its result is SEALED-A-s33's result. Bit-for-bit reproducibility of that recipe was already shown by SEALED-A-s33-RERUN (job 26077: identical `best.ckpt` sha256, on the same node type).
- The override does take effect (step 1). The model yaml is merged after the task config in both 0.3.1 and 0.4.0 (`experiment_config.prepare_task_configs`: `merge_task_config(...)` then `exp_config.update(model_config)`). Under 0.4.0 the explicit key would therefore replace the new default `val/batch_inv_norm_rank_mean`. That 0.4.0 claim comes from reading the source; nothing was run on 0.4.0.

## Ways to run an actual retrain (each needs your decision)

1. Add a uid-only tag the way `reve_harness_sealed_a_rerun.yaml` did (`dummy: {rerun: sealed-final-1}`). `dummy` is part of the uid but unused in training (`main.py:116`). This breaks "monitor and nothing else", but only in a key that has no effect.
2. Do nothing. Treat uid identity plus the existing RERUN as the evidence, and use `reve_harness_sealed_final.yaml` as the committed recipe.
3. **Do not** use `--force` on this uid: it would overwrite the original SEALED-A-s33 folder (a read-only backup exists in `~/audit_backups/sealedA_s33_25919/`).

## Pre-queue checks (all clean)

- `grep -nE "^(eval_only|save_test_predictions):" defaults/config.yaml` printed nothing.
- No `defaults/*.job*` backups were left behind.
- `squeue -u $USER` was empty.
