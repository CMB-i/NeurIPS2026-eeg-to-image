# Sealed-phase retrain (2026-10-18)

Status: **recipe decided 2026-10-15: `reve_harness_sealed_final`, seed 33** (explicit `monitor: val/batch_top5_acc`;
same uid as SEALED-A-s33 on neuralbench 0.3.1). SEALED-A-s33 is trained and exported
(`sealedA_s33_v3_submission.zip`, sha256 `2bf85b37d40d6fbbdcc6b424c546fe603be7bccf7a078354c1fb41611ab9cec7`; `best.ckpt`
sha256 `47fd1c69…0114`; both backed up outside git). **Final audit retrain from a recorded commit hash: pending.**
Commit hash of the final run: _to be filled in_. Sealed phase: Oct 28 – Nov 21, 2026.
Registry rows: `PREP-SEALED-1`, `SEALED-A-*`, `SEALED-FINAL-s33`. Dry-run evidence: `results/prep_sealed1/`, `results/sealed_final/`.

## Code version

Git commit **`886b300b9a716675149ef702a959eca35d0f9895`** on branch `main` of `~/neurips2026-eeg-to-image`
(local repository, no remote; created 2026-10-07): "Sealed-phase recipe: harness wrapper, patches, tools,
submission, registry". It contains `slurm/`, `tools/`, `submission/` (no weights), `patches/`, `docs/`,
`results/` summaries and `experiments/registry.csv`. When it was made, every installed-file copy in
`patches/` matched the installed file byte for byte (sha256 table in section 4). Checkpoints, weights,
zips, Slurm logs, caches and `*.bak_*` files are excluded by `.gitignore`.

## 1. What changes from SHO-H

SHO-H (`reve_harness`, `--dataset xu2025alljoined_subjho`) trains on the `stim_train` trials of 16 subjects
and tests on the `stim_test` trials of held-out subjects 9, 12, 15 and 18. The sealed retrain adds those 4
subjects' `stim_train` trials to training. **Model, optimiser, preprocessing, loss and step budget are
unchanged.**

How the current split is made:

- `neuralbench/tasks/eeg/image/datasets/xu2025alljoined_subjho.yaml:24`: `filter_stimuli.query` keeps
  `stim_train` trials of all subjects except 9/12/15/18 and `stim_test` trials of 9/12/15/18 only.
  This file is a local addition, not upstream.
- `…/xu2025alljoined_subjho.yaml:25-31`: `PredefinedSplit` sets test = `label == 'stim_test'` and val = 20%
  of the *training* timelines, drawn at random with `valid_random_state` 33.
  Implementation: `neuralbench/transforms.py:202-274`. Validation is not stratified per subject.
  A non-empty test split is mandatory (`transforms.py:241-242`).
- Subjects 7, 8 and 19 are **not** excluded from training. SHO-H's log shows train Image events from 16
  subjects (`logs/nb_25408.log:24-31`, dry-run REF: 1–8, 10, 11, 13, 14, 16, 17, 19, 20). The phrase
  "7, 8, 19 excluded" in the overlay comment refers to choosing which subjects to hold out. All 20 subjects'
  EDF files are on disk. Sub-8 / sub-19 files are mislabelled upstream; the study maps them
  (`neuralfetch/studies/xu2025alljoined.py:128-137`).
- Config keys that change the split: `data.study.filter_stimuli.query` and
  `data.study.split.valid_split_ratio`.
- **A model yaml cannot override these keys together with `--dataset`.** The dataset overlay is merged
  *after* the model yaml (`neuralbench/experiment_config.py:285-301`), and its `data.study: =replace=: true`
  wipes the model's split keys. A first dry-run confirmed the overrides were silently ignored. The sealed
  yamls therefore carry the full `data.study` block and are run **without `--dataset`**: no dataset gives
  `[None]` (`registry.py:502-503`). The dry-run confirms the resolved `data.study.source` is identical to
  SHO-H's, so the cached events are reused.

## 2. Candidates

| | (a) `reve_harness_sealed_a` | (b) `reve_harness_sealed_b` |
|---|---|---|
| File | `patches/reve_harness_sealed_a.yaml` (sha256 `d9f0bde1…6ffe`) | `patches/reve_harness_sealed_b.yaml` (sha256 `9a8cc665…2401`) |
| Train subjects | all 20 | all 20 |
| Train recordings / segments | 1076 / 1,197,566 | 1173 / 1,305,548 |
| Val | 10% of train recordings: 124 recordings, 138,050 segments, all 20 subjects (3–17% of each subject's recordings) | 2%: 27 recordings, 30,068 segments, only 13 subjects |
| Test (required by `PredefinedSplit`) | `stim_test` of 9/12/15/18: 64 recordings, 64,754 segments, 200 images. **Subjects now seen in training**, so this tests images only | same |
| Epochs × cap | 5 × 6000 = **30,000 steps** (1.60 passes) | 4 × 6000 = **24,000 steps** (1.18 passes) |
| Checkpoint | best `val/batch_top5_acc` (unchanged) | **last epoch: needs a code change, not runnable as-is** |
| uid (seed 33) | `…923-d69579ce` | `…923-2e1ad546` |

Both uids differ from every existing folder in `save/` (none matches), including SHO-H `635444c8`, s34 `70dc0f6e`,
s35 `77152a12` and s36 `9273d9ee`.

**How the existing runs picked their checkpoints** (0-based epoch of 5, read from the logs):
- s33 (25408): epoch 4, the last. Val 0.192 → 0.226 → 0.245 → 0.256 → 0.256; the last step improved by +0.000.
- s34 (25658): epoch 3. Val 0.193 → 0.223 → 0.242 → 0.255; epoch 4 did not improve.
- s35 (25823): epoch 3. Val 0.194 → 0.225 → 0.246 → 0.257; epoch 4 did not improve.

So the best checkpoint was always the last or second-to-last epoch, with validation flat at the end.

**Why (b) needs code.** NeuralBench writes only `best.ckpt` by `trainer_config.monitor`
(`neuralbench/main.py:340-350`, `save_last=False`). `EarlyStopping` on the same monitor is strict, and
`epoch`/`step` are not in `callback_metrics`. A toy Lightning 2.6.6 run with `monitor: epoch` or `monitor:
step` raised `RuntimeError: Early stopping conditioned on metric 'epoch' which is not available`. The
smallest change, **not applied** because it touches installed files:

```diff
--- neuralbench/utils.py   (class TrainerConfig)
+    save_last: bool = False
--- neuralbench/main.py    (setup_trainer, ModelCheckpoint)
-                    save_last=False,
+                    save_last=self.trainer_config.save_last,
```

Then set `trainer_config.save_last: true`, and test and export from `<uid>/last.ckpt` instead of
`best.ckpt`. UNKNOWN: whether adding a field changes existing uids, and how `_test()` picks the checkpoint
(it currently uses `best_model_path`, `main.py:369-382`).

## 3. Commands (candidate a)

```bash
# one-time: install the model yaml (a new file; no existing installed file changes)
cp patches/reve_harness_sealed_a.yaml \
   ~/miniconda3/envs/neuralbench/lib/python3.12/site-packages/neuralbench/models/
# train (repo root; 1 GPU, 2 CPU, 16 GB; logs/nb_<jobid>.log); NO --dataset
NB_SEED=33 sbatch --parsable --export=ALL slurm/nb.sbatch eeg image -m reve_harness_sealed_a --retry
# export the Solver weights (EXPORT-1 path)
python tools/export_submission.py ...   # arguments: UNKNOWN until the checkpoint exists
```

- Seeds: UNKNOWN (one seed 33, or several for an ensemble). SHO-H's seed spread on subject-agg was 0.13–0.15
  (s33 0.1525, s34 0.1300, s35 0.1350), so the ±2σ audit band (`terms.md:31`) depends on which σ is used.
- Expected runtime: about 1.5–2 h per seed. Same 30,000-step budget as SHO-H (25408 1h52, 25658 1h53,
  25823 1h34); MaxRSS 12.0–12.3 GB of the 16 GB limit. UNKNOWN for the larger event table.
- Recipe options still open: UNKNOWN. CLIP+MSE (SHO-7, 25822) finished but hasn't been reviewed here.
  Test-time centering is held back until the batch-order and rules questions are answered (see
  ANALYSIS-CENTER-1/2).

## 4. Files the retrain depends on

**Version control:** committed as `886b300` (see Code version). The audit reruns "from the committed
configuration" (`terms.md:31`). The repository has no remote yet, so how the auditors receive it is UNKNOWN.
The installed `site-packages` files are **not** in git themselves; only their copies in `patches/` are.

Repo files (sha256):

| File | sha256 |
|---|---|
| `slurm/nb.sbatch` (with NB_SEED / NB_EVAL_ONLY / NB_SAVE_PREDS) | `9d53c7fa5f9eb4f321a174e0135cb39a5a6836d3bd221afacd7c57693fe40b04` |
| `patches/reve_harness_sealed_a.yaml` | `d9f0bde19a88b04d2753a0b1570d51c38f9a361fe4cec4c73cd8c9bcbf516ffe` |
| `patches/reve_harness_sealed_b.yaml` | `9a8cc6659e5486f771a7e36053b8304cf36af034e228f7252c97ae3bf2ff2401` |
| `tools/export_submission.py` | `cdda3f76dac338b5321a880e3568c42270171a2857d8675878a272bc938be9a1` |
| `submission/submission.py` (shipped Solver) | `c649d50595727d34e241fb732e84067cee640fec6f9d93858586daa6f8e4f59a` |
| `submission/submission_center.py` (not shipped) | `81aa3c82828d989d2d3f74e07acb34b0344555b4ea17679a57c96aeb0f7e934b` |
| `submission/reve_positions.json` | `f62ca8d7dd4b88e1422ea17348440a41ed0b73b9ff7d12c3b1229492c9b448a5` |
| `experiments/registry.csv` | changes with every update |

Locally modified installed files (`site-packages/`, env `neuralbench`; `patches/pip-freeze.txt` and
`patches/env.yml` record the environment):

| Installed file | sha256 | Copy in `patches/` |
|---|---|---|
| `neuralbench/main.py` | `89fbd2f4a4938b825dfd0b28f2517b8c6633ca9d2c8088dc9443a0b45205c4c7` | `current_neuralbench_main.py` matches |
| `neuralbench/model_factory.py` (harness wrapper) | `ec77843ae3663c102442900717df1d5e61a35954fe86fc3b54f9de0854b9c613` | `model_factory.py` and `current_neuralbench_model_factory.py` match (refreshed 2026-10-07) |
| `neuralbench/callbacks.py` (every-8th-batch test subsample: logging only) | `1df85cc2c43e6d410f44fa9d94552ddf2e06c1cc0bae03243434a67ae1563551` | `callbacks.py` matches |
| `neuralbench/defaults/config.yaml` (pristine, not during a job) | `fe4d1eb46b931c5b793c009c044a3cb0602caec2d839b43ee32586a7a387107a` | `defaults_config.yaml` and `current_neuralbench_defaults_config.yaml` match (refreshed 2026-10-07; were stale with `limit_train_batches: null`; installed has **6000**, the recipe's step cap) |
| `neuralbench/defaults/grid.yaml` (rests at seed `[34]`; nb.sbatch rewrites it per job) | `b4c6b3398f671ce90a287eb24b9e5add5ca2a3b386abe0ff37023a92285070dc` | `defaults_grid.yaml` matches (added 2026-10-07) |
| `neuralbench/tasks/eeg/image/config.yaml` | `716ef349…` | `current_neuralbench_tasks_eeg_image_config.yaml` matches |
| `neuralbench/tasks/eeg/image/datasets/xu2025alljoined.yaml` | `5e5efa46…` | matches |
| `neuralbench/tasks/eeg/image/datasets/xu2025alljoined_subjho.yaml` (local addition) | `f18c756c…` | matches |
| `neuralfetch/studies/xu2025alljoined.py` (collision drop) | `4bb541d36bcfd003cb75a577ec57a854290f9a44d6d56be2581b1b235326d9da` | `xu2025alljoined_loader.py` matches |
| `neuralbench/models/reve_harness*.yaml` (local additions) | — | all six copies match |
| `~/.neuralbench/config.json` (`"CLUSTER": null`, storage paths) | — | `patches/neuralbench_config.json` matches (refreshed 2026-10-07; differed only by a trailing newline) |

**Dropped colliding rows.** `neuralfetch/studies/xu2025alljoined.py:194-195` drops every Image annotation
whose `start` time is shared with another (`duplicated(subset=["start"], keep=False)`), because its image is
ambiguous. Counted by `tools/count_collisions.py` (2026-10-07). It re-reads the raw EDF annotations of all
1520 recordings (subjects 1–20 × sessions 1–4 × blocks 1–19, same file lookup as the study) and applies the
same steps. Per-recording counts: `results/prep_sealed1/collisions.csv`; log `collisions.log`.

| Annotation label | Total | Dropped | Kept |
|---|---|---|---|
| `stim_train` | 1,335,922 | **306** (0.023%) | 1,335,616 |
| `stim_test` | 324,308 | **63** (0.019%) | 324,245 |
| other labels (not used) | 92,660 | 209 (0.226%) | 92,451 |
| **all** | 1,752,890 | **578** (0.033%), in 277 collision groups | 1,752,312 |

- 115 of the 1520 recordings have at least one drop.
- Subject 19 accounts for half of them: 280 rows (0.32%), 99 train and 41 test.
- Subjects 2, 5, 6 and 12 have none.
- The four SHO-H test subjects lose 1 test row in total (subject 9).
- Cross-check: the kept counts equal the cached-event counts from the dry-runs exactly.
  `stim_train` 1,335,616 = sealed-a train + val (1,197,566 + 138,050); `stim_test` 324,245 is the plain
  overlay's test count; the subjects 9/12/15/18 test rows (16,083 + 16,224 + 16,223 + 16,224 = 64,754) match
  SHO-H's test set.

## 5. What an audit rerun needs

1. The `neuralbench` conda env (`patches/env.yml`, `patches/pip-freeze.txt`), plus every installed-file
   modification above applied in place. The audit stack must accept a modified NeuralBench: **UNKNOWN**.
2. Xu2025 Alljoined-1.6M raw EDFs and the DINOv2-giant target cache. The cache can be rebuilt; time UNKNOWN.
3. `slurm/nb.sbatch` or an equivalent single-GPU runner; the env vars it uses (`NB_SEED`); the model yaml.
4. Seeds, the exact command line, and the uid printed in the log.
5. Export: `tools/export_submission.py` → `submission/weights.pt` + `submission.py` + `reve_positions.json`.
6. Determinism of a rerun on another GPU (needed for ±2σ): UNKNOWN; no repeat run of one seed has been done.
7. Method description contents (`terms.md:17, 35`): external corpora (REVE pre-training, DINOv2), compute
   estimate. Template: UNKNOWN; no fact sheet or form is on disk.

## 6. Candidate export (EXPORT-3, 2026-10-08)

SEALED-A-s33 (job 25919) is exported as `sealedA_s33_submission.zip`. It is git-ignored and stays outside
the repo's weights; sha256 `0591105302a4eec5ade594889e2689abc608fe048844ee5a2833104729151c29`, 260,083,089 B.
The zip holds 3 root files: plain `submission.py` (`c649d505…`), `weights.pt` (`9ad46339…`) and
`reve_positions.json`.

- Source checkpoint: `best.ckpt` sha256 `47fd1c69…0114`, unchanged.
- `~/adi_sub/sealedA_s33_load.pt`: sha256 `d3d15d6e…568c`.
- Equivalence (`tools/solver_equivalence.py`, CPU, 2 real test batches): max |NeuralBench − Solver| = 0.0 for
  plain, shuffled and 63-channel decorated inputs; a missing channel raises `ValueError`.
- Organisers' benchopt path, Simulated, 32 channels @256 Hz: fails in `load_model` **by design**. Simulated's
  first 32 standard channel names lack 23 of the 32 Emotiv training channels.
- Simulated, 63 channels @256 Hz: runs end to end, output (64, 1536) float32.
- Whether the sealed data's channel names include all 32 Emotiv names: UNKNOWN. This decides whether
  `load_model` succeeds.

## 7. Warm-up THINGS export (prepared 2026-10-08, NOT run)

For THINGS-H-ep10 (job 26235: `-m reve_harness_ep10`, no `--dataset` = THINGS-EEG2, seed 33,
uid `…924-00e1a5e5`). Run only after 26235 has COMPLETED and its log shows a test result. This follows
the EXPORT-2 / EXPORT-3 path. Nothing here overwrites an existing file; every step refuses if its
target exists.

```bash
cd ~/neurips2026-eeg-to-image
source ~/miniconda3/etc/profile.d/conda.sh && conda activate neuralbench && export CUDA_VISIBLE_DEVICES=
S="$HOME/neuralbench_storage/save/neuralbench.main.Experiment.run,1"
CK=$(ls "$S"/*-00e1a5e5/best.ckpt); sha256sum "$CK"            # record in the registry
grep -aE "Best epoch|top5_acc_size=250:|top5_acc_subject-agg:" logs/nb_26235.log

# 1. best.ckpt -> *_load.pt (keep model.* keys, strip "model.", drop loss.temperature; expect 146 keys)
python - "$CK" ~/adi_sub/things_ep10_load.pt <<'PY'
import os, sys, torch
src, dst = sys.argv[1], sys.argv[2]; assert not os.path.exists(dst), dst
sd = torch.load(src, map_location="cpu", weights_only=True)["state_dict"]
conv = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
ref = torch.load(os.path.expanduser("~/adi_sub/things_best_load.pt"), map_location="cpu", weights_only=True)
assert len(conv) == 146 and list(conv) == list(ref) and all(conv[k].shape == ref[k].shape for k in ref)
assert torch.equal(conv["wrapped_model.bank_positions"], ref["wrapped_model.bank_positions"])  # 63-ch bank
torch.save(conv, dst); print("wrote", dst, len(conv), "keys; dropped", [k for k in sd if not k.startswith("model.")])
PY
sha256sum ~/adi_sub/things_ep10_load.pt

# 2. export (63-ch THINGS order; aborts if bank_positions do not match REVE's bank for THINGS_63)
[ -e ~/submission_things_ep10 ] && { echo "exists"; exit 1; }
python tools/export_submission.py ~/adi_sub/things_ep10_load.pt ~/submission_things_ep10/weights.pt --channels things63
cp -p submission/submission.py submission/reve_positions.json ~/submission_things_ep10/   # plain Solver c649d505..., as EXPORT-2
sha256sum ~/submission_things_ep10/*

# 3. NeuralBench vs Solver on 2 real THINGS-EEG2 test batches: plain, shuffled, "EEG X-REF" names (all must be 0.0)
#    + missing-channel ValueError. THINGS-EEG2 data preparation needed 10-14 GB in earlier runs: run as a
#    CPU-only Slurm job rather than on the login node.
sbatch -p gpu_student --cpus-per-task=2 --mem=16G -J equiv_things -o logs/%x_%j.log --wrap \
  "source ~/miniconda3/etc/profile.d/conda.sh && conda activate neuralbench && export CUDA_VISIBLE_DEVICES= TQDM_DISABLE=1 && \
   python tools/solver_equivalence.py --ckpt ~/adi_sub/things_ep10_load.pt --submission-dir ~/submission_things_ep10 \
     --dataset default --model reve_harness_ep10"
#    (tools/solver_equivalence.py --dataset default = task default study, added 2026-10-08; with 63 THINGS
#     channels the "decorated63" case is all 63 names as "EEG X-REF", shuffled)

# 4. ZIP: root-only, 3 files
[ -e things_ep10_submission.zip ] && { echo "exists"; exit 1; }
zip -j -X things_ep10_submission.zip ~/submission_things_ep10/submission.py ~/submission_things_ep10/weights.pt \
  ~/submission_things_ep10/reve_positions.json
unzip -l things_ep10_submission.zip; sha256sum things_ep10_submission.zip; stat -c "%s bytes" things_ep10_submission.zip
```

Decide whether to upload only if the local single-trial top5_acc_size=250 beats THINGS-H's 0.3858 by more than
seed noise. THINGS has a single seed; Xu2025's seed sd was about 0.004 single-trial. The warm-up is
indicative only.
