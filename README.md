# EEG → Image Decoding · NeurIPS 2026 EEG/EMG Foundation Challenge (Track 1)

Decoding which natural image a person is viewing from a single EEG epoch, using the **REVE** EEG
foundation model aligned to frozen **DINOv2** image embeddings. Our entry for **Track 1 (EEG-to-Image)**
of the [EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io/tracks.html), a NeurIPS 2026 competition.

> Given a single EEG epoch recorded while a person views a natural image, retrieve that image from a held-out gallery
> by ranking candidates in a frozen **DINOv2** embedding space. Metric: **Top-5 retrieval accuracy**.

We build on the **REVE** EEG foundation model and train with [NeuralBench](https://facebookresearch.github.io/neuroai/neuralbench/) on our university DGX (A100).

---

## Current standing

| What | Score | Notes |
|---|---|---|
| Public warm-up leaderboard | **0.30 · rank 14** | REVE-base trained on THINGS-EEG2 (Adi) |
| Best local REVE (Xu2024) | 17.4 % ± 0.8 | 3 seeds, 250-way, chance 2 % |
| Best local EEGNet (THINGS-EEG2) | 29.6 % | seed 33, subject-aggregated top-5 |

Full history → [`results/RESULTS.md`](results/RESULTS.md) · every run → [`experiments/registry.csv`](experiments/registry.csv)

## Key dates

| Phase | Dates | Scored on | Submissions |
|---|---|---|---|
| Warm-up | Sep 21 → **Oct 25** | THINGS-EEG2 public test (63 ch) | 5 / person / day |
| Registration closes | **Oct 24** | | |
| **Sealed final** | Oct 28 → **Nov 21** (AoE) | hidden Alljoined cohort · 11 new people · **Emotiv 32 ch · 256 Hz** | **1 / person / day** |
| Reproducibility audit | after Nov 21 | top-3 must re-train within ±2σ | |

⚠️ The warm-up leaderboard is **not** the final test. Select models on held-out-subject Xu2025 scores. See [`docs/COMPETITION.md`](docs/COMPETITION.md).

## Repository layout

```
.
├── README.md                ← you are here
├── docs/
│   ├── COMPETITION.md       ← rules, phases, submission contract
│   ├── SETUP.md             ← reproduce our environment on the DGX
│   ├── TROUBLESHOOTING.md   ← every failure we hit and its fix
│   └── ROADMAP.md           ← the plan to beat 0.30
├── slurm/                   ← job scripts (train / download / retry)
├── experiments/
│   ├── registry.csv         ← one row per run  (the source of truth)
│   ├── TEMPLATE.md          ← copy for each new experiment
│   └── EXP-*.md             ← per-experiment notes
├── results/RESULTS.md       ← summary tables
├── tools/                   ← metrics collection, checkpoint inspection, cluster snapshot
├── submission/              ← competition Solver template
├── patches/                 ← our edits to NeuralBench (filled by tools/snapshot_cluster.sh)
└── configs/                 ← example NeuralBench user config
```

## Quick start (DGX)

```bash
# one-time: environment + config → docs/SETUP.md
sbatch slurm/nb.sbatch eeg image --dataset xu2025alljoined --prepare --retry
sbatch slurm/nb.sbatch eeg image --dataset xu2025alljoined -m reve --debug
NB_SEED=33 sbatch --export=ALL slurm/nb.sbatch eeg image --dataset xu2025alljoined -m reve

python tools/collect_metrics.py logs/nb_<jobid>.log         # print headline metrics
python tools/inspect_ckpt.py   path/to/best.ckpt           # shapes & key prefixes
bash tools/snapshot_cluster.sh                              # record patches + env for the audit
```

## Working rules

1. **Every run answers a question.** Write it in the registry *before* submitting.
2. **One seed by default.** Re-seed only to settle a close (< 2 %) comparison.
3. **Never leave the GPU idle.** Chain the next run with `-d afterok:<id>`.
4. **`--debug` before every full run**; risky ideas on Xu2024 first (~30 min).
5. **Log the result the same day**: score, checkpoint path, job id.
6. **Nothing secret or large in git**: no weights, data, logs, or passwords.

## Team

Charvi · Adi · Krithi · Sukriti — supervised by Dr. Dipti Mishra, Mahindra University.
