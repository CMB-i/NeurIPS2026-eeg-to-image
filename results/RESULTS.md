# Results

Headline metric: `top5_acc_subject-agg` (NeuralBench), the closest local proxy to the sealed score.
Also reported: `top5_acc_size=250` (single-trial, ≈ the warm-up metric). Local numbers are **directional only**.
Numbers marked (1/8) come from the NeuralBench test stage, which keeps every 8th batch; "full" is the whole
64,754-segment test set scored offline from saved predictions. All SHO runs: subjho split, test subjects 9/12/15/18,
200 candidate images (chance 2.5%).

## Baselines (early)

### Xu2024 (Alljoined-1, 64 ch) · 250 candidates · chance 2.0 %

| Model | Seed 33 | Seed 34 | Seed 35 | Mean ± std |
|---|---|---|---|---|
| EEGNet | 7.03 | 9.31 | 8.72 | **8.4 ± 1.2** |
| REVE | 18.36 | 16.80 | 17.06 | **17.4 ± 0.8** |

### THINGS-EEG2 (63 ch) · warm-up dataset

| Model | Top-5 subj-agg | Top-5 single-trial | Notes |
|---|---|---|---|
| EEGNet (seed 33) | 29.6 | 12.3 | local test split |
| REVE (Adi) | – | – | 0.30 on warm-up leaderboard (rank 14), as reported by Adi; not in our registry |
| REVE, harness-matched (THINGS-H, epoch 3) | **76.6** | 38.6 | **0.38 on warm-up leaderboard** = single-trial, matches local 0.3858 |

## Xu2025 subject-held-out (selection split)

### SHO-H recipe (`reve_harness`, full fine-tune, lr 1e-4, 5 epochs, 6000-batch cap, ClipLoss)

| Seed | Best epoch | Subject-agg (1/8) | Single-trial (1/8) |
|---|---|---|---|
| 33 | 4 | 0.1525 | 0.0725 |
| 34 | 3 | 0.1300 | 0.0682 |
| 35 | 3 | 0.1350 | 0.0694 |
| 36 | 4 | 0.13875 | 0.0691 |
| **Mean ± sd** | | **0.139 ± 0.0096** | **0.0698** |

**Seed noise: differences below ~3 pts subject-agg are noise.**

### Levers tried (one seed each unless stated; all compared against the SHO-H mean)

| Run | Change | Subject-agg (1/8) | Single-trial (1/8) | Verdict |
|---|---|---|---|---|
| SHO-1 (pre-harness) | reve.yaml preprocessing | ≈0.131 | | harness-matched ≈ same |
| EXP-B | init from THINGS-trained weights (`-c`) | 0.126 | | no gain |
| SHO-2 | frozen REVE + LoRA r4, flatten head | 0.1013 | 0.0497 | worse |
| SHO-LP | frozen REVE + linear probe (`reve.yaml`) | 0.0275 | 0.0271 | worse (near chance) |
| SHO-3 | lr **3e-5** (`reve_harness_lr3e5`) | 0.1288 | 0.0641 | no gain |
| SHO-4 | lr **3e-4** (`reve_harness_lr3e4`) | 0.1438 | 0.0737 | no gain |
| SHO-5 | **10 epochs** (`reve_harness_ep10`; also stretches OneCycle) | 0.1663 | 0.0659 | +2.7 pts on the 1/8 subsample, but on the full test set 0.1925 vs SHO-H s33 0.1988 → not a real gain (1 seed) |
| SHO-6 | symmetric CLIP + learned temperature (exp(T)=6.58) | 0.1363 | 0.0652 | no gain |
| SHO-7 | CLIP 0.25 + MSE 0.75 | 0.1000 | 0.0581 | worse |
| AUG-1 | train-time augmentation (channel dropout 0.10, shift ±10/200, noise 0.05) | pending | pending | seeds 33 (26212), 34 (26213), 35 (26221). Rule (full-test subject-agg, 2-seed mean): keep if ≥ 0.219 and each seed > 0.180; drop if < 0.209; else s35/s36 decide |

**The 1/8 subsample is noisy** (every 8th batch). For decisions prefer the full-test subject-agg scored from saved
predictions: SHO-H s33 0.1988, s34 0.1800; SHO-3 0.1625; SHO-4 0.1988; SHO-5 0.1925. All of SHO-3/4/5 are inside
the SHO-H range once the full test set is used.

### Offline analysis on the full test set (saved predictions)

| Variant | Subject-agg (full) | Single (full) |
|---|---|---|
| SHO-H s33 / s34 / s36 | 0.1988 / 0.1800 / 0.1875 | 0.0705 / 0.0692 / 0.0706 |
| **SHO-H mean (3 seeds, full test)** | **0.1888 (sd 0.0095)** | **0.0701** |
| Weight soup (2 / 5 models) | 0.1075 / 0.0875 | 0.0597 / 0.0566 |
| Embedding ensemble s33+s34 | 0.1925 | 0.0720 |
| Embedding ensemble, all five | 0.1900 | 0.0748 |
| Per-batch centering (batch 64), s33 / s34 | 0.2763 / 0.2700 | 0.0726 / 0.0732 |
| Ensemble s33+s34, per-batch centering | 0.3200 | 0.0753 |
| Per-subject centering (upper bound), s33 | 0.2650 | 0.0715 |
| Centering with all segments shuffled, s33 / s34 | 0.1813 / 0.1787 | 0.0689 / 0.0693 |
| Centering shuffled within subject, s33 | 0.2688 | 0.0711 |
| Global mean centering, s33 | 0.1825 | 0.0693 |
| Running mean (decay 0.9), saved order / shuffled, s33 | 0.2663 / 0.1813 | 0.0716 / 0.0695 |

All centering numbers are measured on the test set (no held-out selection). Reading: centering removes a
per-subject embedding offset, so it only helps when each batch comes from one subject. The public pipeline gives
batches of consecutive trials of one recording (93.8% of 64-row blocks are single-recording); the sealed batch
order is unknown, and whether the method is allowed under "do not train" is unasked. Weight soups and plain
ensembles are dropped.

## Sealed-A retrains (train on all 20 subjects, 10% validation; test subjects are now seen)

| Run | Job | Best epoch | Test subject-agg | Single-trial | Notes |
|---|---|---|---|---|---|
| SEALED-A-s33 | 25919 | 4 | 0.264 | | `best.ckpt` sha256 `47fd1c69…0114`; exported as `sealedA_s33_submission.zip` |
| SEALED-A-s34 | 25920 | 4 | 0.271 | | |
| SEALED-A-s35 | 26076 | 4 | 0.2537 | 0.0955 | val 0.193 → 0.252 |
| SEALED-A-s33 rerun | 26077 | 4 | 0.2637 | 0.0934 | **`best.ckpt` sha256 `47fd1c69…0114`, bit-identical to 25919**; same validation curve and test metrics |

Mean over seeds 33/34/35: 0.263. Not comparable with SHO-H (test subjects seen in training; tests unseen images only).

**Determinism:** the rerun of seed 33 reproduced the checkpoint bit for bit on the same node (dgxa) and software.
Untested: a different GPU/node. This is our strongest evidence for the ±2σ audit; σ itself comes from the seed spread above.

## Solver fallback (v3, not shipped by default)

Zero-filling missing channels, SHO-H s33 weights, full test set (measured on test):

| Channels zero-filled | Subject-agg | Single-trial |
|---|---|---|
| 0 | 0.1988 | 0.0705 |
| 1 (P4) | 0.2037 | 0.0705 |
| 3 (P4, P2, F2) | 0.1963 | 0.0706 |
| ≥5 | `load_model` raises ValueError | |

Raw Emotiv EDFs label the channel "Afz" (61 of 62 sampled files); the Xu2025 loader renames it "AFz". v3 matches
names case-insensitively for this reason.

## Codabench warm-up uploads

(From the user's own screenshots/notes; the DGX registry rows EXPORT-1/2 and B04 still need these scores.)

| Submission | Top-5 | Top-1 | Notes |
|---|---|---|---|
| shoH_submission(_v2) (Xu2025-trained, 32 ch) | 0.0471 | 0.0105 | v1 = v2; format check; hardware mismatch |
| things_submission (THINGS-H epoch 3, 63 ch) | 0.38 (single-trial; 0.15 top-1; 477 s) | | rank 13; matches local 0.3858 |
| Adi (REVE, `-m reve --force`) | 0.30 | | rank 14, as reported by Adi |

## Observations

- REVE ≈ 2× EEGNet on Xu2024 and is more stable across seeds.
- Seed-to-seed spread on subject-agg ≈ ±0.01 (n=4); gaps under ~3 pts need replication.
- The sealed score aggregates repeats within each subject (subject-agg), so the selection metric is subject-agg;
  single-trial is only a secondary check. (Earlier note that averaging repeats "does not transfer" was wrong.)
- Hyperparameter tuning of the full fine-tune has plateaued; the remaining untested levers are train-time
  augmentation (AUG-1) and the centering question.
- THINGS-EEG2 holds the same pictures as Xu2025 (16,740 of 16,749 files identical). The 200 Xu2025 test images are
  exactly the 200 THINGS-EEG2 test images, and none of them is in THINGS train. So THINGS-EEG2 adds subjects, not
  images, and training on its train split would not leak our Xu2025 test images. Prior evidence (EXP-B) says
  THINGS-initialised weights do not help on Xu2025.
- Decisions should use the full-test subject-agg (saved predictions), not the 1/8 subsample.