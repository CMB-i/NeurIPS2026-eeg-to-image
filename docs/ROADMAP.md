# Roadmap: sealed-phase close-out

**Backbone: REVE (brain-bzh/reve-base) with a linear head. Selection metric: Top-5 subject-agg on held-out Xu2025 *subjects*.**
Status as of 2026-11-20. Deadline: Sun 2026-11-22 04:29 IST.

## Done

- [x] Starter kit read; `meta` has channel names; harness preprocessing identified (120 Hz, [0.1,75] filter, RobustScaler, clamp 20, baseline, window −0.2 → +0.8 s)
- [x] Xu2025 downloaded and prepared (20 subjects); colliding markers patched (578 of 1.75M rows dropped). Patch equivalent to upstream PR #276
- [x] Subject-held-out split (`xu2025alljoined_subjho`: test subjects 9/12/15/18)
- [x] Harness-matched training (`reve_harness` + `_HarnessReveWrapper`); SHO-H full-test subject-agg 0.1888 (sd 0.0095, 3 seeds)
- [x] Lever sweep: lr, epochs, LoRA/frozen probe, symmetric CLIP + temperature, CLIP+MSE, soups, ensembles, THINGS warm-start/co-training. None beat SHO-H beyond noise
- [x] AUG-1 (train-time augmentation): DROPPED. Full-test mean 0.1733 vs 0.1888
- [x] THINGS-INIT: 0.1975, AMBIGUOUS (one effective replicate), not adopted
- [x] Centering: dead on shuffled test; not used
- [x] L2-normalising embeddings before aggregation: worse (−0.006 mean). Raw averaging stays
- [x] Norm-power test (weight embeddings by norm^α): α=0 (no weighting) wins; α=0.5 −0.004, α=1 −0.009 subj-agg. Dropped
- [x] Sealed recipe fixed: candidate (a), seed 33, `reve_harness_sealed_final`
- [x] SEALED-A-s33 rerun bit-identical on the same node (sha256 `47fd1c69…0114`)
- [x] Solver v3 verified on the real Codabench worker (warm-up score 0.09 for Xu2025 on THINGS)
- [x] Solver v3 tested on sealed input shape (32 ch, 120 Hz, 120 samples, shuffled names with "Afz", B=64/3/1)
- [x] Official FAQ read; 0.4.0 vs 0.3.1 diff (`results/version_check/`); 0.4.0 full parity blocked on NEMAR data (`docs/XU2025_SPLIT_PARITY_031_vs_040.md`)
- [x] Registration and team organisation on Codabench done
- [x] Backups on the Mac outside git: sealed v3 zip (`2bf85b37…`), `best.ckpt` and the SEALED-A-s33 job folder
- [x] Warm-up board: THINGS-H 0.84, two-model ensemble (zA) 0.86
- [x] **Sealed Day-1 upload complete**: `sealedA_s33_v3_submission.zip` scored **0.000876** on the sealed board (current best)
- [x] Sealed-phase exploration (31 ablations): image-bank CLIP, P2 repeat-group, RKD distillation, 3-seed ensemble, single all-data seed — none produced an upload beating 0.000876
- [x] **Krithi's SEALED-A s33 audit reproduction completed 2026-11-20** on dgxa 3g.20gb slice, uid `923-d69579ce` matches `docs/SEALED_RETRAIN.md` section 2
- [x] **Audit evidence committed (ad2096b)**: `SEALED_A_FINAL_REPRODUCTION_REPORT`, `PATCH_APPLICATION_AUDIT`, `XU2025_SPLIT_PARITY_031_vs_040`, `configs/neuralbench_config.sealedA_s33.audit.json`, `slurm/nb_sealedA_s33_audit.sbatch`
- [x] **Tag `sealed-final` pushed to GitHub** on commit `ad2096b`
- [x] **Method description committed**: `docs/METHODS.md` (REVE-base + DINOv2 pretraining declared, compute estimate, audit tag)
- [x] SEALED_RETRAIN.md commit hash filled in

## Saturday 2026-11-21

- [ ] Verify `sealed-final` tag resolves correctly on GitHub (contents of `docs/`, `patches/`, `slurm/`, `configs/` are reachable)
- [ ] Decide upload strategy for remaining slots (2 remaining; best-of-last-five counts):
  - Hold at 0.000876 (safe) — audit path proven reproducible
  - OR probe `sealed_all33.zip` (single all-data seed 33; more training data than sealedA_s33, no ensembling penalty). Staged at `uni:~/adi_sub/sealed_all33.zip` and `~/Downloads/sealed_all33.zip` (md5 verified)
  - NOT `sealed_full3.zip` (3-seed L2-normed ensemble; our 2/2 prior tests of this averaging style LOST on sealed)
  - NOT `c19157c5` (P2 final run; group-loss dead per matched proxy)
- [ ] If uploading a second candidate: use Saturday's 1/day slot, let it score, keep 0.000876 as fallback
- [ ] Monitor Codabench board for any late-day movement

## Sunday 2026-11-22 (deadline 04:29 IST)

- [ ] Optional: upload one final candidate using the last 1/day slot if Saturday revealed a clear winner
- [ ] Confirm best team score is the intended submission
- [ ] Nothing else — audit path is complete

## After Nov 21

- [ ] Audit support (`docs/SEALED_RETRAIN.md`, `docs/SEALED_A_FINAL_REPRODUCTION_REPORT.md`, `docs/PATCH_APPLICATION_AUDIT.md`, `docs/METHODS.md`, `experiments/registry.csv`, tag `sealed-final`)
- [ ] Repo cleanup (archive historical `patches/reve_harness_*`, `slurm/week1_*`, `submission/_variant*` into `_archive/` subdirs; defer to post-deadline to avoid last-minute path breakage)
- [ ] Workshop presentation (if top-3)

## Open questions (not blocking)

- Audit environment: 0.3.1 or 0.4.0? (Discord thread pending)
- Is HuggingFace Xu2025 data acceptable, or must it come from NEMAR `nm000134`? (Starter-kit discussion)