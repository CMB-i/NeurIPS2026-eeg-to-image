# Method description

NeurIPS 2026 EEG/EMG Foundation Challenge — Track 1 (EEG-to-image retrieval)
Team: visualtranslators
Audit tag: `sealed-final` (commit ad2096b, GitHub `CMB-i/NeurIPS2026-eeg-to-image`)

The final submitted entry is the two-member ensemble `ens2` (see [Final submission](#final-submission)). Everything below up to that section describes the single-model recipe (sealedA seed 33) that both members and the audit reproduction share.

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
- THINGS-EEG2 (`gifford2022large`) was used only in warm-up and exploratory runs (`experiments/registry.csv`: THINGS-H, THINGS-INIT, EXP-B). It is not part of the `reve_harness_sealed_a` recipe: `patches/reve_harness_sealed_a.yaml` declares only the `Xu2025Alljoined` study and loads REVE from `brain-bzh/reve-base`, and the documented training command (below) passes no `-c` warm-start checkpoint. THINGS-INIT was judged AMBIGUOUS and not adopted (`docs/ROADMAP.md`).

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

## Final submission

The final submitted entry is a **two-member ensemble, `ens2`**:

| Member | Recipe | Seed | Weights md5 |
|---|---|---|---|
| sealedA s33 | `reve_harness_sealed_a` | 33 | `5a7986cbb26efcb5c396921e6d71099f` |
| sealedA s34 | `reve_harness_sealed_a` | 34 | `3594f8feec58f06ec7c6d8ef2f884171` |

- Both members: REVE-base + Linear(512 → 1536) head, harness-matched preprocessing (as above), trained on all 20 Xu2025 subjects with the same recipe.
- Output: the **raw mean** of the two members' 1536-d outputs (no normalisation, no weighting).
- Solver: `submission/submission_ens2.py` (sha256 starts `d9dfc75f`; full value `d9dfc75f41d0ddfe12a9d655901c953b00b78ebba858b0f2ef8d54640ddcd1a4`, verified against the file in this repo). Checker: `submission/check_ens2.py`.
- `ens2` zip: sha256 `cd1a00d3a82c5c6cf560edd545929d5f2d5a66e20a40d13128d4a513472f3366`, 520,156,114 B (not in git; see `docs/ARTIFACTS.md`).
- The member that scored 0.000876 alone is sealedA s33, shipped as `sealedA_s33_v3_submission.zip` (sha256 `2bf85b37d40d6fbbdcc6b424c546fe603be7bccf7a078354c1fb41611ab9cec7`, also recorded in `docs/SEALED_RETRAIN.md`).

### Correctness checks (256 real windows)

From `experiments/dgx_nov21_22/ens2_check/checks_42773.log` (CPU, 256 real test windows of shape 32 × 120, dataset order equal to training order):

| Check | Result |
|---|---|
| Ensemble output vs manual mean of the two members, max abs diff | 0.0 |
| 1-member ensemble vs the shipped v3 Solver on the same weights, max abs diff | 0.0 |
| Shuffled rows / repeated call, max abs diff | 0.0 / 0.0 |
| Batch sizes 1, 7, 64, max abs diff | 1.9e-6 |
| Members differ (sanity) | 3.5 max abs diff; mean cosine between members 0.667 |
| CPU ms per batch of 64: one member / ensemble | 4325.7 / 8490.4 (ratio 1.96) |

Projected grader runtime of about 5,166 s was extrapolated by the maintainers from this CPU timing ratio. It was not measured on the grader. The absolute figure is not in a repo log.

### Scores

| Entry | Sealed-board score | Source |
|---|---|---|
| `ens2` (s33 + s34) | rank 63 (exact score not recorded here) | maintainer-reported (Codabench); not in repo files |
| sealedA s33, single | 0.000876 (rank 64 at the time) | `docs/ROADMAP.md` for the score; rank maintainer-reported |
| sealedA s35, single | 0.000807 | maintainer-reported |
| sealed_all33 | 0.000479 | maintainer-reported |
| Adi's 6-member ensemble | 0.00075 | maintainer-reported |

### Evidence for the ensemble choice

The offline control blending the two members (0.5·s33 + 0.5·s34, px_eval, sharp 200-way gallery, 800 queries, paired bootstrap against s33 alone) gave top-5 **+0.0050** with a 95% CI of [−0.0125, +0.0225] (`experiments/dgx_nov21_22/ubp_test/blend_42733.log`). The interval spans zero, so **the ensemble choice was not statistically supported offline**.

### Alternative candidates (not submitted as final)

- **sealedA_s34** alone: same recipe, seed 34. Checkpoint sha256 `adef4172db75e77c53bb43545b1ec6bab50ae78b1b456c2c497b2d52636db2ce`; single-model zip sha256 `570bdc054709a5766106c28c7e902dad5daf126cd7251186e00e2b05365770a6`. It is the second member of `ens2`.
- **sealed_all33**: single seed 33 trained on the all-20-subjects set including `stim_test` trials from the public partition (allowed by the rules; the sealed test is 11 new subjects). Sealed score 0.000479 (maintainer-reported), below sealedA s33. We make no claim about why. The exact held-out subject and the recipe yaml filename were not recorded in the repo.

## Patches in the installed NeuralBench that did not touch the sealed models

### RKD-1 (train-only relational loss)

The installed NeuralBench 0.3.1 also carries RKD-1. It changes `pl_module.py` and `main.py`; see
`patches/neuralbench_pl_module_rkd1.diff`, `patches/neuralbench_main_rkd1.diff`, `patches/reve_harness_rkd.yaml`
and `patches/README_RKD1.md`.

- **What it does:** adds a train-only RKD-style relational auxiliary loss, `L = L_clip + λ·L_rel` with λ = 17.5.
- **When it's active:** only when env `NB_RKD=1` and `dummy.rkd > 0` (yaml `reve_harness_rkd`) are both set. Eval-only runs force λ = 0.
- **Effect when inactive:** the code path is bitwise identical to the unpatched module, and baseline cache uids are unchanged.
- **Sealed models:** it played no part in training or packaging any sealed model. All sealed-A runs predate it (installed 2026-11-19), and the export script and solver do not import NeuralBench.
- **Result:** the single experiment that used it lost (subj-agg top-5 0.1637 vs 0.1988).

Post-deadline experiments (Nov 21–22) used further local patches to `pl_module.py` / `main.py` / `image.py` (bank loss, AUX-CONCEPT, TEXT-1, image blur). Their diffs are under `experiments/dgx_nov21_22/*/`; none was used for any submitted weights, and results are in `docs/NEGATIVE_RESULTS.md`.

## Declarations

- **Data:** Xu2025 Alljoined-1.6M (`xu2025alljoined`), downloaded from HuggingFace after accepting its licence gate. The repo's loader declares the licence as `CC-BY-NC-SA-4.0` (`patches/xu2025alljoined_loader.py:67`); use is non-commercial. Training used the public `stim_train` trials of all 20 subjects (plus the public `stim_test` trials of subjects 9/12/15/18 as a local test set). No access to the sealed test split at any point.
- **Pretrained models:** REVE-base (`brain-bzh/reve-base`, fine-tuned end to end) and frozen DINOv2-giant (`facebook/dinov2-giant`, target space only).
- **THINGS-EEG2:** warm-up and exploratory runs only (see Pre-training disclosures); no submitted weights derive from it according to `patches/reve_harness_sealed_a.yaml` and the training command above.
- **CLIP text tower:** used only in the post-deadline TEXT-1 experiment (`experiments/dgx_nov21_22/post_deadline/text/`); not in any submitted model.
- **Scoring harness:** unmodified. Our changes are confined to the NeuralBench training environment (`patches/`) and the Solver.
- **Compute:** 2 CPU / 16 GB RAM / one A100 MIG slice per account via `sbatch` (see Compute estimate).
