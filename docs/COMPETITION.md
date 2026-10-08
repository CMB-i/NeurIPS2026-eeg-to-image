# Competition reference

Source: [Tracks & Data](https://neural-interfaces26.github.io/tracks.html) · [Rules](https://neural-interfaces26.github.io/rules.html) (first checked 2026-10-02; starter-kit commit 2067faf read 2026-10-06).
The official pages take precedence over this summary.

## Task

- Input: **one** EEG epoch recorded during natural-image viewing.
- Output: a 1536-d embedding that ranks held-out candidate images in a **frozen DINOv2-giant** space.
- Metric: **Top-5 retrieval accuracy** against the held-out candidate set (higher is better).
- Train and test images never overlap → the model must generalise to new images.
- Sealed test also uses **participants never seen in training** → cross-subject generalisation.

### How scoring aggregates (corrected 2026-10-08)

- **Warm-up**: pooled **single-trial** Top-5 over all test segments (public `objective.py:85-91`).
- **Sealed**: predictions for repeated presentations of the same image are **aggregated within each
  subject before retrieval, then the subject-level results are averaged** (`competition_image.md:45`).
  Only prose is public; the aggregation code is not.
- So our selection metric is NeuralBench `top5_acc_subject-agg`, not single-trial. Earlier versions of
  this page said averaging repeats does not apply to the score; that was wrong for the sealed phase.

## Phases

| | Warm-up | Sealed final |
|---|---|---|
| Dates | Sep 21 → Oct 25, 2026 | Oct 28 → Nov 21, 2026 (AoE) |
| Test data | THINGS-EEG2 public test split | Alljoined 2026 cohort (hidden) |
| Hardware | research-grade, 63 ch, 1000 Hz | **Emotiv, 32 ch, 256 Hz** |
| Participants | the 10 THINGS-EEG2 subjects | **11 new people** |
| Submissions | 5 / participant / day | **1 / participant / day** |
| Counts for ranking | no (indicative; leakage possible) | **yes** |

Registration closes **Oct 24**. Fact-sheet requirements/deadline (a Codabench task): **not found on disk, still to check**.

## Training data (Track 1)

| Dataset | NeuralBench name | Ch | Hz | Subj | Size | Role for us |
|---|---|---|---|---|---|---|
| THINGS-EEG1 | `grootswagers2022human` | 63/128 | 1000 | 50 | 44 GB | not used |
| THINGS-EEG2 | `gifford2022large` (default) | 63 | 1000 | 10 | 59 GB | warm-up target; 63-ch checkpoints |
| Alljoined-1 | `xu2024alljoined` | 64 | 512 | 8 | 4.4 GB | early test bed |
| **Alljoined-1.6M** | `xu2025alljoined` | **32** | **256** | **20** | ~128 GB | **our training data; matched to the sealed test** |

Notes (2026-10-08): 16,740 of the 16,749 Xu2025 stimulus files are byte-identical THINGS-EEG2 images,
and the 200 Xu2025 test images equal the 200 THINGS-EEG2 test images (none in THINGS train). So THINGS-EEG2
adds subjects, not new images, and warm-up scores of Xu2025-trained models have possible image overlap.
Sealed images are hidden; overlap unknown.

Pre-training on any **public, redistributable** dataset is allowed (`terms.md:17`). Every external corpus and a
compute estimate must be declared in the final method description. Closed clinical data and the sealed split
are forbidden. Licences remain in force (THINGS images CC BY 2.0 non-commercial; Xu2025 CC BY-NC-SA 4.0).
Our final recipe uses **only Xu2025** (no THINGS-EEG2 pre-training).

## Submission contract

A submission is a zip with `submission.py`, weights and helper files **at the zip root** (one Python file only).

```python
class Solver(CompetSolver):
    def load_model(self, meta):   # meta: ch_names, n_chans, n_times, sfreq, chs_info, n_outputs, device, submission_dir
        ...
        return model              # must expose model.predict(X) -> (batch, n_outputs)
```

- `X` is `(batch, n_chans, n_times)` after the harness preprocessing (120 Hz defaults, window −0.2 → 1.0 s).
- `meta` **does** contain channel names (`ch_names`) and `chs_info`.
- Our Solver (`submission/submission.py`, `REVE-SHO-H`) selects its 32 training channels **by name** from
  `meta["ch_names"]` (names normalised like the organisers: `removeprefix("EEG ").split("-",1)[0]`), so one file
  works for 32-ch and 63-ch inputs. It errors loudly on missing or duplicated channels. A spare
  `submission_v3.py` (zero-fills ≤4 missing channels with a warning) is prepared but not shipped by default.
- Inside `predict`: float32 → interpolate to 200 samples → per-window per-channel z-score → clamp ±15 → REVE
  with stored electrode positions → mean over tokens → linear head (1536).
- `brain-bzh/reve-base` and `dinov2-giant` are pre-cached on the worker; only braindecode REVE is guaranteed.
- During `load_model`/`predict`: do not train, do not download competition data, do not write into the submission
  directory (`participate.md:30`). Whether batch-statistic centering is allowed is **unasked/unknown**.

## Limits

- Inference: full test pass in **< 3600 s on one A100**.
- Storage: 15 GB per Codabench profile, shared across all uploads (a submission zip is ~260 MB).
- Training compute: uncapped (our own quota: 2 CPU / 16 GB / 1 A100).

## Reproducibility audit

Top-3 per track are re-trained by the organisers from the committed config and re-scored on the sealed split;
the score must land within **±2σ** of the submitted one (`terms.md:31`, `timeline.md:19-23`). Required: method
description, training + inference code, pre-training disclosures, compute estimate (`terms.md:17,35`).
→ Keep `patches/`, `slurm/`, configs and the registry complete; see `docs/SEALED_RETRAIN.md`.
Open: whether the audit stack accepts our patched NeuralBench; whether reruns are deterministic (test queued).

## Links

- Starter kit: <https://github.com/neural-interfaces26/2026-competition/tree/main/tracks/image_decoding>
- Codabench Track 1: <https://www.codabench.org/competitions/17974/>
- NeuralBench Track 1 guide: <https://facebookresearch.github.io/neuroai/neuralbench/auto_examples/biosignal_challenge_2026/plot_track1_eeg_to_image.html>
- Discord: <https://discord.gg/yZv8KqKMpH>