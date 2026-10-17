# Roadmap: win the sealed phase

**Backbone: REVE (brain-bzh/reve-base) with a linear head. Selection metric: Top-5 subject-agg on held-out Xu2025 *subjects*.**
The warm-up leaderboard (THINGS-EEG2) is a format check, not the target. Status as of 2026-10-17.

## Done

- [x] Starter kit read; `meta` has channel names; harness preprocessing identified (120 Hz, [0.1,75] filter, RobustScaler, clamp 20, baseline, window −0.2 → +0.8 s)
- [x] Xu2025 downloaded and prepared (20 subjects); colliding markers patched (578 of 1.75M rows dropped). Patch is equivalent to upstream PR #276 (identical kept events in all 1,520 recordings)
- [x] Subject-held-out split (`xu2025alljoined_subjho`: test subjects 9/12/15/18)
- [x] Harness-matched training (`reve_harness` + `_HarnessReveWrapper`); SHO-H full-test subject-agg 0.1888 (sd 0.0095, 3 seeds)
- [x] Lever sweep: lr, epochs, LoRA/frozen probe, symmetric CLIP + temperature, CLIP+MSE, soups, ensembles, THINGS warm-start/co-training. None beat SHO-H beyond noise
- [x] AUG-1 (train-time augmentation): DROPPED. Full-test mean 0.1733 over 3 seeds vs 0.1888
- [x] THINGS-INIT (harness-matched THINGS-H init for Xu2025): 0.1975, AMBIGUOUS, one effective replicate, not adopted
- [x] Centering: dead. Sealed batches are shuffled and may mix participants (official FAQ); shuffled test lost 1-2 pts
- [x] L2-normalising embeddings before aggregation: worse (−0.006 mean). Raw averaging stays
- [x] Sealed recipe fixed: plain candidate (a), seed 33, `reve_harness_sealed_final` (explicit `monitor: val/batch_top5_acc`; same uid as SEALED-A-s33 on 0.3.1)
- [x] SEALED-A-s33 rerun is bit-identical on the same node (sha256 `47fd1c69…0114`)
- [x] Solver v3 verified on the real Codabench worker (warm-up upload ran, score 0.09 on THINGS as expected for a Xu2025 model)
- [x] Solver v3 tested on the stated sealed input (32 ch, 120 Hz, 120 samples, shuffled names with "Afz", B=64/3/1)
- [x] Official FAQ read (starter kit `a66bc23`); 0.4.0 vs 0.3.1 diff done (`results/version_check/`)
- [x] Registration and team organisation on Codabench done
- [x] Backups on the Mac outside git: sealed v3 zip (`2bf85b37…`), `best.ckpt` and the SEALED-A-s33 job folder
- [x] Warm-up board: THINGS-H 0.84, two-model ensemble (zA) 0.86 (Score column, exact metric unconfirmed); sealed v3 zip ran without error (0.09)

## In progress / next

- [ ] DGX week-1 queue (jobs 28117-28143): wd03, bs128, bs256 (seeds 33/34), gated seeds 35/36 and a gated sealed retrain, one REVE-large seed, then the results bundle. Results around Oct 21-23: `results/week1/SUMMARY.md`
- [ ] Pull the bundle to the Mac (`~/bundles/LATEST.txt` on the DGX), restore the five Mac master docs, commit
- [ ] Teammate's `reve_full` weights scored 1.00 on the board: ask what it was trained on (likely leaked). Do not quote it
- [ ] Discord: which environment does the audit use (0.3.1 or 0.4.0)? Is HuggingFace Xu2025 data acceptable, or must it come from NEMAR? Do teammates' quotas add up for the sealed phase?
- [ ] Reconcile the DGX git history with GitHub, then record the commit hash for the final sealed retrain in `docs/SEALED_RETRAIN.md` and tag it `sealed-final`
- [ ] Method description draft: Xu2025 only (no THINGS), REVE-base fine-tune, loader patch, 0.3.1 environment, compute used
- [ ] Krithi reproduces SHO-H with our patches
- [ ] Norm-power test (weight embeddings by norm^alpha, CPU): prompt written, not confirmed run

## Warm-up (ends Oct 25, about 01:30 IST)

- Nothing more needed. Do not upload zC (1 GB, upload failed, contains the teammate's weights)

## Sealed · Oct 28 – Nov 21

- [ ] Day 1: upload `sealedA_s33_v3_submission.zip` (sha256 `2bf85b37d40d6fbbdcc6b424c546fe603be7bccf7a078354c1fb41611ab9cec7`) unless the week-1 results change the recipe. Only the best of the last five sealed submissions counts (starter-kit docs)
- [ ] 1 submission per day per participant; only submit models that passed the equivalence check
- [ ] After Nov 21: audit support (`docs/SEALED_RETRAIN.md`, registry, commit hash)