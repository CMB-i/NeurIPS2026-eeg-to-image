# Roadmap: win the sealed phase

**Backbone: REVE (brain-bzh/reve-base) with a linear head. Selection metric: Top-5 subject-agg on held-out Xu2025 *subjects*.**
The warm-up leaderboard (THINGS-EEG2) is a format check, not the target. Status as of 2026-10-08.

## Done

- [x] Starter kit read; `meta` has channel names; harness preprocessing identified (120 Hz, [0.1,75] filter, RobustScaler, clamp 20, baseline, window −0.2 → 1.0 s)
- [x] Xu2025 downloaded and prepared (20 subjects); colliding markers patched (578 of 1.75M rows dropped)
- [x] Subject-held-out split (`xu2025alljoined_subjho`: test subjects 9/12/15/18)
- [x] Harness-matched training (`reve_harness` + `_HarnessReveWrapper`)
- [x] Export + Solver (name-based channel selection), equivalence with NeuralBench max diff 0.0
- [x] Codabench pipeline validated end to end (warm-up: THINGS-trained 0.38, Xu2025-trained 4.71%)
- [x] Lever sweep, one at a time (see RESULTS.md): lr, epochs, LoRA/frozen probe, symmetric CLIP + temperature, CLIP+MSE, soups, ensembles, THINGS warm-start. None beat plain SHO-H beyond seed noise (±0.01 subject-agg)
- [x] SHO-H seeds 33–36 → mean 0.139 subject-agg (sd 0.0096), 0.0698 single-trial
- [x] Sealed-A retrain (all 20 subjects, 10% val) seeds 33, 34 done; seed 35 and determinism rerun queued
- [x] Audit prep: local git (886b300 → fbabb63), patches/ synced, `docs/SEALED_RETRAIN.md`, collision counts

## In progress / next (Oct 8 → 25)

- [ ] Sealed channel names/montage: confirm from docs; decide Solver strictness (v3 fallback ready)
- [ ] AUG-1: train-time augmentation (channel dropout, time shift, noise) inside the wrapper, seeds 33/34; keep only if ≥ ~3 pts above the SHO-H mean on both
- [x] Determinism rerun: SEALED-A-s33 rerun (26077) reproduced `best.ckpt` bit for bit (same node dgxa). Still untested: different node/GPU
- [ ] σ for the audit band from sealed seeds 33/34/35 (test 0.264 / 0.271 / 0.2537, seen-subject)
- [ ] Pick the sealed seed by validation (not by the seen-subject test score)
- [ ] Per-batch / running-mean centering: ask organisers (allowed? batches consecutive per subject? best vs latest score counts?). Offline gain ≈ +8 pts only with single-subject batches; shuffled batches lose 1–2 pts
- [ ] Discord: what the guide's REVE 84.75 / EEGNet 28.13 baseline measures
- [ ] **Registration confirmed before Oct 24**; fact-sheet requirements/deadline on Codabench
- [ ] Krithi reproduces SHO-H with our patches (replace her frozen-probe run)
- [ ] Method description draft (datasets: Xu2025 only; compute estimate)
- [ ] Reconcile DGX git history with GitHub (from the Mac), then push

## Buffer · Oct 23–25

- [ ] Freeze the recipe; final warm-up upload of the exact sealed Solver as a format check

## Sealed · Oct 28 – Nov 21

- [ ] Day 1: plain Solver from the chosen sealed model. Zip held ready: **`sealedA_s33_v3_submission.zip`** (Solver v3: casefold matching + ≤4-channel zero-fill; sha256 `2bf85b37d40d6fbbdcc6b424c546fe603be7bccf7a078354c1fb41611ab9cec7`). The strict-Solver zip `sealedA_s33_submission.zip` (`05911053…`) is the fallback. Seed to be confirmed by validation
- [ ] If centering is allowed and best-score counts: day 2 = `running0.9` variant, keep the better one
- [ ] 1 submission/day max; only submit models that already passed the equivalence check
- [ ] After Nov 21: reproducibility audit support (`docs/SEALED_RETRAIN.md`, registry, commit hashes)