# Method description

NeurIPS 2026 EEG/EMG Foundation Challenge — Track 1 (EEG-to-image retrieval)
Team: visualtranslators
Audit tag: `sealed-final` (commit ad2096b, GitHub `CMB-i/NeurIPS2026-eeg-to-image`)

## Model

REVE-base (brain-bzh/reve-base, ~70M parameters) initialised from the public pretrained checkpoint, wrapped in a thin harness that interpolates 120-sample windows to the 200 samples REVE expects. Output: linear projection to 1536 dimensions, matching DINOv2-giant's embedding space. Aggregation across tokens: mean.

State-dict: 144 REVE-side keys unchanged from the pretrained bank. Fine-tuning adds a projection head; no architectural modifications to REVE.

## Preprocessing

Applied by the NeuralBench harness on the recorded EEG:
- Downsample to 120 Hz
- Window −0.2 to +0.8 s relative to stimulus onset
- Band-pass filter 0.1–75 Hz
- Notch filter 50 Hz and 60 Hz
- Baseline correction over 0.0–0.2 s
- Per-recording RobustScaler
- Clamp absolute values to ±20

Inside the solver at inference:
- Linear interpolation 120 → 200 samples (REVE's expected input length)
- Per-window, per-channel z-score (population std, clamp_min 1e-6)
- Clamp to ±15
- Forward through REVE with stored 32-channel electrode positions

## Training data

Xu2025 Alljoined-1.6M (`xu2025alljoined`): 20 participants, 32-channel Emotiv headset, 256 Hz sampling. Downloaded from HuggingFace under its CC-BY-NC-SA 4.0 licence. Total ~128 GB.

Training split: `stim_train` trials from all 20 subjects plus `stim_test` trials from subjects 9/12/15/18 used as a local held-out test set. No private clinical data used.

Collision filter applied in `neuralfetch/studies/xu2025alljoined.py`: all annotation rows whose onset time duplicates another row in the same recording are dropped before label parsing (578 of 1,752,890 rows removed; 0.033%). This patch is equivalent to upstream PR #276 (same kept events in all 1,520 recordings).

Resulting splits (sealed-A recipe): 1,197,566 train / 138,050 validation / 64,754 test segments.

Images for retrieval candidates: the 200 held-out images from the Xu2025 test set (byte-identical to the 200 THINGS-EEG2 test images, none in THINGS train).

## Training recipe

Recipe `reve_harness_sealed_a` (or equivalent `reve_harness_sealed_final`), seed 33:
- Loss: ClipLoss, `norm_kind="y"`, fixed temperature, asymmetric (mean reduction)
- Optimizer: AdamW, lr=1e-4, weight_decay=0.05
- Schedule: OneCycleLR, max_lr=1e-4, pct_start=0.1, cosine anneal, step interval
- Epochs: 5
- Batch cap: 6,000 batches per epoch (30,000 total optimizer steps ≈ 1.6 passes over train)
- Precision: 32-true
- Gradient clip: 1.0
- Checkpoint selector: best `val/batch_top5_acc`, patience 5

Reproducibility: rerun of seed 33 on the same node produced `best.ckpt` bit-identical to the original (sha256 `47fd1c69…0114`). Independent reproduction on 2026-11-20 by a teammate on a different account produced uid `923-d69579ce` matching `docs/SEALED_RETRAIN.md` section 2.

## Compute estimate

Hardware: Mahindra University DGX (1× A100-SXM4-40GB, MIG slices 1g.5gb to 4g.20gb; per-account quota 2 CPU / 16 GB RAM / 1 GPU).

Per-seed training runtime: ~1.5–3 h on a 3g.20gb MIG slice. Peak memory ~12–14 GB.

Project-total A100-hours (training + evaluation + ablations across the 8-week project): approximately 150–200 A100-hours.

Inference: full sealed test pass in ~5 minutes on one A100 (observed 477 s during warm-up).

## Pre-training disclosures

- REVE-base: public weights from `brain-bzh/reve-base` on HuggingFace. Original paper: El Ouahidi, Y., et al. "REVE: A Foundation Model for EEG Across Tasks and Montages" (arXiv:2510.21585). Used as initialization; all REVE weights are fine-tuned during our training.
- DINOv2-giant: public weights from `facebook/dinov2-giant` on HuggingFace. Used frozen as the target embedding space; never fine-tuned.
- No other pre-training.
- THINGS-EEG2 (`gifford2022large`) was explored during warm-up but is NOT used in the final sealed recipe.

## Inference

Solver class `Solver(CompetSolver)` in `submission/submission.py` (shipped inside `sealedA_s33_v3_submission.zip`, sha256 `2bf85b37d40d6fbbdcc6b424c546fe603be7bccf7a078354c1fb41611ab9cec7`).

`load_model` reads channel names from `meta["ch_names"]` and matches the 32 Emotiv training channels:
1. Exact match first
2. Case-insensitive match (handles the `Afz`/`AFz` labelling inconsistency in raw Emotiv EDFs)
3. 1–4 missing channels are zero-filled with a warning
4. 5+ missing channels or post-casefold collisions raise

`predict(X)`: applies the inference-side preprocessing above and returns raw (un-normalised) 1536-d float32 embeddings. The organisers' scorer averages raw predictions per (subject, image) before rank computation; L2-normalising before averaging was tested and hurt (−0.006 subject-agg), so we return raw.

No training, data download, or filesystem writes occur during `load_model` or `predict`.

## Audit reproducibility

Tag: `sealed-final` on commit `ad2096b` (`main` branch of https://github.com/CMB-i/NeurIPS2026-eeg-to-image).

Environment: NeuralBench / neuralfetch / neuralset / neuraltrain 0.3.1, exca 0.5.29, Python 3.12.14, torch 2.6.0 (CUDA 12.4). Full `pip freeze` in `patches/pip-freeze.txt`, conda env in `patches/env.yml`.

Installed-file modifications applied from committed diffs in `patches/`: `main.py`, `model_factory.py`, `callbacks.py`, `defaults/config.yaml`, `tasks/eeg/image/config.yaml`, two `xu2025alljoined*.yaml` dataset files, and `neuralfetch/studies/xu2025alljoined.py`. Snapshot-match verification in `docs/PATCH_APPLICATION_AUDIT.md`.

Training command (from a clean checkout at tag `sealed-final`):

```bash
NB_SEED=33 sbatch --parsable --export=ALL slurm/nb.sbatch eeg image \
  -m reve_harness_sealed_a --retry
```

Expected uid: `923-d69579ce`. Expected `best.ckpt` sha256: `47fd1c69e1c1be24eca7e0435585422920fc3a071405eeaa7e82437baee70114` on the same node (dgxa); other hardware is expected to produce predictions within ±2σ of the submitted scores but not necessarily bit-identical weights.

Reproduction evidence: `docs/SEALED_A_FINAL_REPRODUCTION_REPORT.md` (source-identity SHA-256s, environment and configuration parity, data/split/cache verification).

Submission export: `tools/export_submission.py` converts the Lightning checkpoint (strip `model.` prefix, drop `loss.temperature`) into `weights.pt` for the Solver. The equivalence check `tools/solver_equivalence.py` must pass (max absolute difference 0.0) between NeuralBench output and Solver output on real batches before zipping and uploading.

## Alternative candidates

For the sealed phase we also prepared:

- **sealedA_s34**: same `reve_harness_sealed_a` recipe as sealedA_s33, seed 34. Checkpoint sha256 `adef4172db75e77c53bb43545b1ec6bab50ae78b1b456c2c497b2d52636db2ce`. Exported with `tools/export_submission.py --channels xu2025`; submission zip sha256 `570bdc054709a5766106c28c7e902dad5daf126cd7251186e00e2b05365770a6`. Covered by tag `sealed-final` (same recipe, different seed — audit team invokes with `NB_SEED=34`).
- **sealed_all33**: alternative candidate, single seed 33, trained on the all-20-subjects training set plus `stim_test` from the Alljoined public partition (TODO: confirm exact held-out subject from the training logs). Allowed per the rules (training on public `stim_test` is explicitly permitted; sealed test is 11 new subjects with unseen images). TODO: commit recipe yaml filename before audit.