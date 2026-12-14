# RKD-1 patch (installed 2026-11-19; recorded here 2026-11-22)

This patch adds a train-only relational auxiliary loss (RKD-style) to NeuralBench 0.3.1. The installed
environment has it, but `patches/` did not record it until now. **It is inert unless both flags below are set.**
It was used only for the RKD-1 experiment, which **lost**: subj-agg top-5 0.1637 vs 0.1988 for the matched
SHO-H s33 control.

## Files

| Patch file | Applies to | From → to (sha256) |
|---|---|---|
| `neuralbench_pl_module_rkd1.diff` | `neuralbench/pl_module.py` | pristine 0.3.1 `d146d695…` (equals the pip RECORD hash) → installed `1322ad4f…` |
| `neuralbench_main_rkd1.diff` | `neuralbench/main.py` | `patches/current_neuralbench_main.py` `3a74ce31…` (pristine + the earlier recorded patches) → installed `8d1e8c7c…` |
| `reve_harness_rkd.yaml` (already in `patches/`) | `neuralbench/models/reve_harness_rkd.yaml` | `7fc24afb…`. This is `reve_harness.yaml` + `dummy: {rkd: 17.5}` |

Apply from the site-packages root with `patch -p1 < <diff>`. Applying both diffs to the "from" files reproduces the
installed files byte for byte; this was checked on 2026-11-22.

## What it does

- `pl_module.py`: adds `dino_relation_loss(pred, target)`. This is the MSE between the off-diagonal entries of the
  cosine-similarity matrices of the L2-normalised predictions and the **detached** targets.
- `pl_module.py`: adds `BrainModule(rkd_lambda=0.0)`. When `rkd_lambda > 0`, train steps only use
  `L = L_clip + rkd_lambda * L_rel`, and log `train/loss_clip` and `train/loss_rkd`. Val, test and predict are unchanged.
  The patch adds no parameters or buffers, so the state_dict and the 146-key export contract are unchanged.
- `main.py`: `rkd_lambda = Experiment.dummy["rkd"]`. Training raises unless `NB_RKD=1` and `dummy.rkd > 0`
  are both set or both unset. Eval-only runs force `rkd_lambda = 0`. Also adds `import os`.

## Inertness

- **Flags:** env `NB_RKD=1` **and** `dummy.rkd > 0`. The only yaml that sets the dummy is `reve_harness_rkd.yaml`.
- **When neither is set:** `rkd_lambda = 0` and the training step takes the original branch
  (`loss = self.loss(loss_pred, loss_true)`). A CPU check on 2026-11-19 found the λ=0 path bitwise identical to the
  pre-patch module.
- **Uids:** `dummy` is part of the cache uid, so the baseline uids are unchanged. On 2026-11-21/22, the patched
  code still resolved sealed-A s33 → `…923-d69579ce` and SHO-H s34 → `…923-70dc0f6e`.

## Sealed final training / packaging path

- **Not touched.** All sealed-A training runs (s33 `d69579ce`, s34 `8ab074cb`, s35 `7f94ecb8`) and their eval-only
  prediction runs completed before the patch was installed (2026-11-19 10:46).
- **No sealed_final run exists** in `~/neuralbench_storage/save`.
- **Packaging can't see it:** `tools/export_submission.py` and `submission/submission_v3.py` import only torch and
  braindecode, never neuralbench, so packaging cannot reach this code.
- **NeuralBench runs after the install:**
  - the RKD probe/Step-C runs (they set the flags);
  - later experiments that never set `NB_RKD`;
  - eval-only `…27c244b6` (2026-11-21), where eval-only forces λ = 0.

## Revert

Restore the pristine files with `pl_module.py.bak_rkd` and `main.py.bak_rkd` (installed next to them), or apply
the diffs with `patch -R -p1`.
