# EEG → Image decoding · NeurIPS 2026 EEG/EMG Foundation Challenge, Track 1

Team **visualtranslators**. Given a single EEG epoch recorded while a person views a natural image, retrieve that image from a gallery by ranking candidates in a frozen **DINOv2-giant** embedding space. Challenge: [EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io/tracks.html).

Our model fine-tunes **REVE-base** (`brain-bzh/reve-base`) with a linear 1536-d head under [NeuralBench](https://facebookresearch.github.io/neuroai/neuralbench/) 0.3.1, trained on **Xu2025 Alljoined-1.6M only** (all 20 subjects, CLIP loss, 5 epochs × 6,000 batches, harness-matched preprocessing).

**Final submission:** `ens2`, the raw mean of two same-recipe models (sealedA seeds 33 and 34). Details, scores, hashes and the honest statistical caveat are in [`docs/METHODS.md`](docs/METHODS.md#final-submission). The offline evidence for the ensemble was a +0.0050 top-5 gain with a CI spanning zero.

## Documentation

| Doc | Contents |
|---|---|
| [`docs/METHODS.md`](docs/METHODS.md) | Model, preprocessing, training recipe, final submission, declarations |
| [`docs/NEGATIVE_RESULTS.md`](docs/NEGATIVE_RESULTS.md) | What did not work, with logs and CIs |
| [`docs/POST_DEADLINE.md`](docs/POST_DEADLINE.md) | Untested ideas and the protocol to test them |
| [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md) | Weights and zips that are not in git, with hashes |
| [`docs/SEALED_RETRAIN.md`](docs/SEALED_RETRAIN.md) | Sealed recipe, commands, hashes, audit needs |
| [`docs/SEALED_A_FINAL_REPRODUCTION_REPORT.md`](docs/SEALED_A_FINAL_REPRODUCTION_REPORT.md) | Audit reproduction report |
| [`docs/PATCH_APPLICATION_AUDIT.md`](docs/PATCH_APPLICATION_AUDIT.md) | Installed-file patches vs committed diffs |
| [`docs/COMPETITION.md`](docs/COMPETITION.md), [`docs/SETUP.md`](docs/SETUP.md), [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md), [`docs/ROADMAP.md`](docs/ROADMAP.md) | Rules, environment, failures and fixes, history |

## Repository layout

| Path | What it holds |
|---|---|
| `docs/` | Documentation (above) |
| `slurm/` | Job scripts (train, download, score, gated chains) |
| `patches/` | Our edits to the installed NeuralBench, model yamls, env files (checked by sha256) |
| `configs/` | NeuralBench user config examples and the audit config |
| `tools/` | Export, scoring, solver-equivalence and cluster-snapshot tools |
| `submission/` | Competition Solvers. `submission_v3.py` is the single-model sealed upload; `submission_ens2.py` + `check_ens2.py` are the final ensemble |
| `experiments/` | `registry.csv` (one row per run), per-experiment notes, `dgx_nov21_22/` post-deadline scripts, diffs and logs |
| `results/` | `RESULTS.md` and per-experiment outputs |

No weights, checkpoints, zips or data are in git; see `docs/ARTIFACTS.md`.

## Reproduce

Environment: NeuralBench / neuralfetch / neuralset / neuraltrain 0.3.1, Python 3.12, torch 2.6.0 (see `patches/env.yml`, `patches/pip-freeze.txt`, [`docs/SETUP.md`](docs/SETUP.md)). Apply the patches in `patches/` and verify with `docs/PATCH_APPLICATION_AUDIT.md`.

Train one member from a checkout of tag `sealed-final` (no `--dataset`, all 20 subjects):

```bash
NB_SEED=33 sbatch --parsable --export=ALL slurm/nb.sbatch eeg image -m reve_harness_sealed_a --retry
```

Seed 34 is the same command with `NB_SEED=34`. Expected uid for seed 33: `923-d69579ce`; expected `best.ckpt` sha256 on the same node is in `docs/METHODS.md`.

Package and check:

```bash
python tools/export_submission.py <load.pt> <out>/weights.pt --channels xu2025   # checkpoint → weights.pt
python tools/solver_equivalence.py ...                                          # NeuralBench vs Solver, max diff must be 0.0
python submission/check_ens2.py <folder>   # ensemble: folder holds submission.py (= submission_ens2.py), weights_a.pt, weights_b.pt, reve_positions.json
```

Export details are in `docs/SEALED_RETRAIN.md`. The ensemble zip is the ensemble solver, `reve_positions.json`, and the two weight files.

## Working rules (kept from the project)

1. Every run answers a question; write it in `experiments/registry.csv` first.
2. Seed sd is large relative to most effects: decide on paired bootstrap CIs, ideally with two seeds.
3. A control must reproduce before a comparison is trusted.
4. After every job, `grep -n "eval_only\|save_test_predictions" <neuralbench>/defaults/config.yaml` must print nothing.
5. Nothing secret or large in git. Back up checkpoints and zips outside git with their sha256.
