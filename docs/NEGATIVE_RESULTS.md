# Negative and null results

Everything here failed to improve on the baseline or was not deployable. Each number cites the log or doc it comes from, under `experiments/dgx_nov21_22/` unless a path says otherwise.

## Protocols (do not mix the tables)

**SEALED-A protocol.** Models trained on all 20 subjects with `reve_harness_sealed_a`, seed 33. Scored with `px_eval` (window mode), 200-way **sharp** gallery, 800 (subject, image) queries, paired 95% bootstrap (2,000 resamples). Baseline sealedA s33: **top-5 0.3563, top-1 0.1412**. A matched second baseline, sealedA s34, is top-5 0.3538 (`smooth_test/out_42304.log`).

**SHO-H protocol.** Subject-held-out: training excludes the 4 test subjects. Same `px_eval` settings, but matched baselines are about 0.175 top-5. **Not comparable** to the SEALED-A table.

## SEALED-A protocol

| Idea | Result vs baseline (top-5, sharp 200-way) | Source |
|---|---|---|
| Static fovea blur of targets, kernel 51 (UBP-style, seed 33) | 0.2400 (−0.1163, CI [−0.1487, −0.0850]); top-1 0.0900 (−0.0512). On the *blurred* gallery it scores 0.3900 vs 0.2637, which is irrelevant to the sharp hidden gallery. | `ubp_test/eval_42729.log` |
| Blend 0.5·s33 + 0.5·blurred model | 0.3150 (−0.0413, CI [−0.0675, −0.0175]) | `ubp_test/blend_42733.log` |
| Blend 0.7 / 0.3 | 0.3463 (−0.0100, CI [−0.0300, +0.0088]) | same |
| Blend 0.85 / 0.15 | 0.3588 (+0.0025, CI [−0.0125, +0.0175]) | same |
| Control: 0.5·s33 + 0.5·s34 blend | 0.3613 (+0.0050, CI [−0.0125, +0.0225]) | same |
| Bank loss P1 (seed 33) | 0.3400 (−0.0163, CI [−0.0413, +0.0088]); top-1 0.1338 (−0.0075, CI [−0.0288, +0.0125]) | `bank_test/eval_42771.log` |
| TEXT-1: CLIP-text auxiliary head, λ = 0.1 (post-deadline, seed 33) | top-5 0.3563 (+0.0000, CI [−0.0175, +0.0187]); top-1 0.1525 (+0.0112, CI [−0.0037, +0.0262]). No top-5 gain, so it fails the pass bar (CI lower bound above 0). | `post_deadline/text_run/eval_42781.log` |

The control row is the seed-to-seed noise floor of one paired comparison: blending two same-recipe models moved top-5 by +0.005 with a CI of about ±0.018. The 0.85 blend is indistinguishable from it.

### Post-hoc embedding corrections

| Idea | Result | Source |
|---|---|---|
| kNN smoothing against the image bank (k 10 or 50, τ 0.02/0.05, β 0.25/0.5, on s33) | Lowers top-5 by 16 to 28 points (−0.1825 to −0.2762 across that grid). | `smooth_test/out_42304.log` |
| Milder bank smoothing (β 0.05, various k) | Within noise: point estimates between −0.0125 and +0.0063, all CIs span 0. β ≥ 0.1 is negative or flat. | `smooth_test/out2_42602.log` (blocks for the three seeds) |
| CSLS (k 5 to 50) | +3.6 to +6.5 points top-5 across s33/s34/s35 (e.g. s33 +0.0575, CI [+0.0325, +0.0838], at k=5). **Transductive**: it needs the whole query set at once. A stateless scorer that sees shuffled batches cannot use it, so it is not deployable. | `smooth_test/csls_42644.log` |
| Fixed-vector hubness correction (ridge-fitted vector, α up to 1.0) | No setting beat the baseline with a CI above zero. A few 200-way point estimates were slightly positive but not distinguishable from 0 (e.g. +0.0050, CI [−0.0225, +0.0350]); larger α is clearly negative (to −0.125). On the 16,740-way gallery it collapsed: baseline top-5 is 0.0050 to 0.0150 and the corrected score is 0.0000 to 0.0050. | `smooth_test/hubfix_42649.log` |

## SHO-H protocol (subject-held-out)

These matched baselines are about 0.175 top-5 and are **not comparable to the 0.3563 table above**.

### AUX-CONCEPT (concept-classification auxiliary head, λ = 0.1)

Metric: `px_eval`, 800 queries, 200-way sharp gallery, paired 95% bootstrap.

| Seed | Candidate uid / matched baseline uid | top-1 | top-5 |
|---|---|---|---|
| s34 | …973-2be0ffff / …1043-92d453f4 | 0.0400 → 0.0413 (+0.0013, CI [−0.0100, +0.0125]) | 0.1750 → 0.1775 (+0.0025, CI [−0.0150, +0.0200]) |
| s36 | …973-3778e296 / …950-9273d9ee | 0.0625 → 0.0488 (−0.0138, CI [−0.0275, −0.0012]) | 0.1787 → 0.1775 (−0.0013, CI [−0.0187, +0.0175]) |

Source: `aux_concept/auxc_eval_42830.log`. No top-5 gain at either seed; top-1 is slightly worse at s36.

### Multi-layer auxiliary loss (Adi)

0.0289 vs 0.0293 on Adi's own proxy. Reported by Adi; **not reproduced here** and no log of it is in this repo.

## Earlier dead ends (pre-deadline)

Listed with their sources in `docs/ROADMAP.md` and `results/RESULTS.md`:

- Lever sweep (lr, epochs, LoRA / frozen probe, symmetric CLIP + temperature, CLIP+MSE, soups, ensembles, THINGS warm-start / co-training): none beat SHO-H beyond noise.
- AUG-1 train-time augmentation: full-test mean 0.1733 vs 0.1888. Dropped.
- THINGS-INIT: 0.1975, ambiguous (one effective replicate). Not adopted.
- Per-batch centering: dead on shuffled test.
- L2-normalising embeddings before aggregation: −0.006 mean. Raw averaging stays.
- Norm-power weighting (norm^α): α = 0 wins; α = 0.5 −0.004, α = 1 −0.009.
- RKD-1 relational loss: subj-agg top-5 0.1637 vs 0.1988 (`docs/METHODS.md`).
- Sealed-phase exploration (31 ablations; image-bank CLIP, P2 repeat-group, RKD distillation, 3-seed ensemble, single all-data seed): none gave an upload beating 0.000876 at the time.
