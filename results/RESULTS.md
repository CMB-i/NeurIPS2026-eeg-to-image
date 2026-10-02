# Results

Headline metric: `test/full_retrieval/top5_acc_subject-agg` (NeuralBench).
Competition metric: single-epoch Top-5 on the hidden set; local numbers are **directional only**.

## Baselines

### Xu2024 (Alljoined-1, 64 ch) · 250 candidates · chance 2.0 %

| Model | Seed 33 | Seed 34 | Seed 35 | Mean ± std |
|---|---|---|---|---|
| EEGNet | 7.03 | 9.31 | 8.72 | **8.4 ± 1.2** |
| REVE | 18.36 | 16.80 | 17.06 | **17.4 ± 0.8** |

### THINGS-EEG2 (63 ch) · warm-up dataset

| Model | Seed | Top-5 subj-agg | Top-5 full | Top-1 subj-agg | Notes |
|---|---|---|---|---|---|
| EEGNet | 33 | **29.6** | 12.3 | 10.1 | local test split |
| REVE (Adi) | – | – | – | – | **0.30 on warm-up leaderboard, rank 14** |

## Competition experiments

| Exp | Train | Init | Xu2025 held-out Top-5 | Leaderboard | Status |
|---|---|---|---|---|---|
| EXP-A | Xu2025 | reve-base | | | planned |
| EXP-B | THINGS-EEG2 → Xu2025 | Adi's REVE | | | planned |

## Observations

- REVE ≈ 2× EEGNet on Xu2024 and is more stable across seeds.
- Seed-to-seed spread ≈ ±1 %: differences below ~2 % need a second seed.
- Averaging repeated trials (instance-agg) lifts EEGNet THINGS-EEG2 to 44 %, but the
  competition scores single epochs, so it does not transfer.
- - EEGNet seed 34 on THINGS-EEG2 was cancelled at ~4h45m (val batch top-5 had converged at ~0.326, no test eval run), so seed 33 is the only EEGNet number on this dataset.
