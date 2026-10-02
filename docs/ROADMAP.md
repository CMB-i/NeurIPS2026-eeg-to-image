# Roadmap: beat 0.30, win the sealed phase

**Backbone: REVE (brain-bzh/reve-base). Selection metric: Top-5 on held-out Xu2025 *subjects*.**
The warm-up leaderboard (THINGS-EEG2) is a format check, not the target.

## Week 1 · Oct 2–8: matched baseline + transfer

- [ ] Clone the official starter kit; confirm `meta` fields (channel names?) and whether the harness pre-filters EEG
- [ ] Get Adi's training command; keep `weights.pt` (REVE + 1536-d head, 63 positions) as the THINGS-EEG2 starting point
- [ ] Download + prepare Xu2025 (7.7 GB); add `max_jobs: 1` config; check whether its split holds out **subjects**
- [ ] **EXP-A** REVE trained on Xu2025 only (1 seed)
- [ ] **EXP-B** Adi's THINGS-EEG2 REVE → fine-tune on Xu2025 (32 Emotiv positions, lower LR)
- [ ] Write `tools/export_submission.py` (Lightning ckpt → `weights.pt`); one warm-up submission from our pipeline

## Week 2 · Oct 9–15: one lever at a time on the winner

- [ ] Fine-tuning: full vs LoRA/adapters vs frozen backbone + head
- [ ] LR / epochs / warm-up schedule
- [ ] Add Xu2024 (Alljoined, 64 ch) as extra training data
- [ ] Loss: symmetric CLIP, learnable temperature

## Week 3 · Oct 16–22: bigger bets

- [ ] Multi-dataset pre-training (THINGS-EEG1 + EEG2 + Xu2024) → Xu2025 fine-tune
- [ ] Ensembles of 2–3 models (inference budget: 60 min on one A100)
- [ ] Cross-subject robustness: subject-held-out validation, augmentation

## Buffer · Oct 23–25

- [ ] **Registration confirmed before Oct 24**
- [ ] Freeze approach; write method description draft (datasets + compute declared)

## Sealed · Oct 28 – Nov 21

- [ ] Clean re-train of the final recipe from committed config (audit-ready)
- [ ] 32-channel export; dry-run `Solver` locally with a 32-ch dummy batch
- [ ] 1 submission/day max: only submit models that already won locally
