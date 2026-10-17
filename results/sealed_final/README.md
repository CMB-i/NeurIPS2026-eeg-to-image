# SEALED-FINAL-s33

**Status: not queued.** See `STOPPED.md`. On 0.3.1 the recipe resolves to SEALED-A-s33's uid (`…923-d69579ce`), so no new run can be made without changing the uid.

The checks below apply to a retrain made under a **distinct uid** (for example with a `dummy.rerun` tag; see STOPPED.md, option 1). Compare against SEALED-A-s33 (job 25919, as recorded in `experiments/registry.csv` and `~/audit_backups/sealedA_s33_25919/`).

## Recipe

`neuralbench/models/reve_harness_sealed_final.yaml`, with a copy in `patches/` (sha256 `985a8ae0…cdc1`). It is `reve_harness_sealed_a.yaml` (sha256 `d9f0bde1…6ffe`, unchanged) plus:

```yaml
trainer_config:
  monitor: val/batch_top5_acc
```

Launch form, if it is ever run (no `--dataset`, `NB_SAVE_PREDS` unset):

```
NB_SEED=33 sbatch --parsable --export=ALL slurm/nb.sbatch eeg image -m reve_harness_sealed_final --retry
```

Expected runtime is about 1 h 27 min (SEALED-A-s35 and SEALED-A-s33-RERUN each took 1:27 on dgxa); the registry estimated 1.5–2 h.

## What to check after it finishes

1. **Monitor in effect:** the run's `config.yaml` has `trainer_config.monitor: val/batch_top5_acc`, `mode: max`.
2. **Best epoch:** 4 (0-based, of 5), with `global_step` 30000 in the checkpoint.
3. **Validation curve** (`val/batch_top5_acc` per epoch): 0.190, 0.216, 0.236, 0.252, 0.254.
4. **Test:** `test/full_retrieval/top5_acc_subject-agg` = 0.2637 (0.26375 unrounded); single-trial top-5 0.0934.
5. **Checkpoint:** `sha256sum best.ckpt` should give `47fd1c69e1c1be24eca7e0435585422920fc3a071405eeaa7e82437baee70114`.
6. **If the sha256 differs**, compare weights before concluding anything: load both checkpoints with `torch.load(..., weights_only=False)` and check `torch.equal` on every tensor in `state_dict` (147 tensors), plus `epoch`, `global_step` and `loops`.

## Can the Lightning checkpoint differ in bytes but not in weights?

Yes. SEALED-A-s33's `best.ckpt` (`save_weights_only=True`, Lightning 2.6.6) is a `torch.save` zip archive with 151 entries. It holds five top-level keys:
- `epoch` (4)
- `global_step` (30000)
- `pytorch-lightning_version` ('2.6.6')
- `state_dict` (147 tensors)
- `loops` (progress counters: `fit_loop`, including its epoch, validation, scheduler and optimizer progress, plus `validate_loop`, `test_loop` and `predict_loop`)

It contains no hyperparameters, paths, timestamps or optimizer state. The bytes could still change with identical weights if:
- **Loop counters differ.** `loops` records batch, progress and validation counts. A run that was interrupted and resumed, or that ran a different number of validation batches, would pickle different counters.
- **The software version differs.** A different Lightning version is written into the file, and a different torch version can change the serialization layout or pickle details.
- **Tensor device or storage layout differs.** The pickle records each storage's device (for example `cuda:0`) and how tensors share storages. Saving from a different device index, or with differently shared or contiguous storages, changes the bytes but not the values.

None of these applied to SEALED-A-s33-RERUN, whose sha256 matched exactly on the same node and stack. A byte-identical file is therefore the expected outcome for a same-stack rerun, and a mismatch should be followed by the per-tensor check in step 6.
