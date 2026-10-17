# EEG → Image Decoding · NeurIPS 2026 EEG/EMG Foundation Challenge (Track 1)

Decoding which natural image a person is viewing from a single EEG epoch, using the **REVE** EEG
foundation model aligned to frozen **DINOv2** image embeddings. Our entry for **Track 1 (EEG-to-Image)**
of the [EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io/tracks.html), a NeurIPS 2026 competition.

> Given a single EEG epoch recorded while a person views a natural image, retrieve that image from a held-out gallery
> by ranking candidates in a frozen **DINOv2** embedding space. Metric: **Top-5 retrieval accuracy**.

We fine-tune **REVE-base** (`brain-bzh/reve-base`) with a linear head (1536-d) using
[NeuralBench](https://facebookresearch.github.io/neuroai/neuralbench/) **0.3.1** on our university DGX (A100, MIG slices).
Training data for the final recipe: **Alljoined-1.6M (Xu2025) only**.

---

## Current standing (2026-10-18)

| What | Score | Notes |
|---|---|---|
| Selection metric: SHO-H on held-out Xu2025 subjects | **0.1888 ± 0.0095** | full-test top-5 subject-agg, 3 seeds, 200 candidate images (chance 2.5%) |
| Sealed candidate: SEALED-A-s33 (all 20 subjects) | 0.2637 | test subjects seen in training, not comparable; rerun is bit-identical |
| Warm-up board (Score column) | 0.84 THINGS-H · 0.86 two-model ensemble | warm-up does not count; exact metric of the column unconfirmed |
| Sealed Solver v3 on the real worker | ran without error | scored 0.09 on THINGS, as expected for a Xu2025-trained model |

Full history → [`results/RESULTS.md`](results/RESULTS.md) · every run → [`experiments/registry.csv`](experiments/registry.csv)

## Key dates

| Phase | Dates | Scored on | Submissions |
|---|---|---|---|
| Warm-up | Sep 21 → **Oct 25** | THINGS-EEG2 public test (63 ch) | 5 / person / day |
| Registration | closed **Oct 24** (done) | | |
| **Sealed final** | Oct 28 → **Nov 21** (AoE) | hidden Alljoined cohort · 11 new people · **Emotiv 32 ch · 256 Hz** | **1 / person / day** (best of the last five counts) |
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
│   ├── ROADMAP.md           ← status and next steps
│   └── SEALED_RETRAIN.md    ← sealed recipe, commands, hashes, audit needs
├── slurm/                   ← job scripts (train / download / score / gated chains)
├── experiments/
│   ├── registry.csv         ← one row per run  (the source of truth)
│   ├── TEMPLATE.md          ← copy for each new experiment
│   └── EXP-*.md             ← per-experiment notes
├── results/                 ← RESULTS.md plus per-experiment outputs (scores, logs, reports)
├── tools/                   ← scoring, export, equivalence checks, cluster snapshot
├── submission/              ← competition Solvers (v3 is the sealed upload)
├── patches/                 ← our edits to NeuralBench, model yamls, env (checked by sha256)
└── configs/                 ← example NeuralBench user config
```

## Quick start (DGX)

```bash
# one-time: environment (neuralbench 0.3.1) + patches → docs/SETUP.md
# selection run: Xu2025, held-out subjects 9/12/15/18
NB_SEED=33 NB_SAVE_PREDS=1 sbatch --export=ALL slurm/nb.sbatch eeg image --dataset xu2025alljoined_subjho -m reve_harness --retry
# sealed recipe: all 20 subjects, NO --dataset (same experiment as reve_harness_sealed_a on 0.3.1)
NB_SEED=33 sbatch --export=ALL slurm/nb.sbatch eeg image -m reve_harness_sealed_final --retry

python tools/ensemble_eval.py --run NAME=<uid> ...          # full-test subject-agg from saved predictions
python tools/export_submission.py ...                       # checkpoint → weights.pt (see docs/SEALED_RETRAIN.md)
python tools/solver_equivalence.py ...                      # NeuralBench vs Solver, max diff must be 0.0
grep -n "eval_only\|save_test_predictions" <neuralbench>/defaults/config.yaml   # must print nothing between jobs
bash tools/snapshot_cluster.sh                              # record patches + env for the audit
```

## Working rules

1. **Every run answers a question.** Write it in the registry *before* submitting.
2. **Seeds.** Seed sd on subject-agg is about 0.01, so one seed cannot separate effects under ~0.02. Use two seeds, and decide on the full-test subject-agg from saved predictions, not the every-8th-batch subsample.
3. **A control must reproduce.** Re-score SHO-H (0.1988 / 0.1800 / 0.1875) before trusting a comparison.
4. **Never leave the GPU idle.** Chain jobs with `--dependency=afterany`; `nb.sbatch` refuses to train on a modified config.
5. **After every job** the config grep above must print nothing.
6. **Log the result the same day**: score, checkpoint path, job id, sha256.
7. **Nothing secret or large in git**: no weights, zips, checkpoints, data, logs or passwords. Back up checkpoints and submission zips outside git, with their sha256.
8. **Paste commands only** (no `# comments` after them), and never `rsync` over `docs/` without excludes.