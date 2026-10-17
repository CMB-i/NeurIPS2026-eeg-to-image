# Competition reference

Source: [Tracks & Data](https://neural-interfaces26.github.io/tracks.html) · [Rules](https://neural-interfaces26.github.io/rules.html) (first checked 2026-10-02; starter-kit commits 2067faf read 2026-10-06 and a66bc23 read 2026-10-15).
The official pages take precedence over this summary.

## Task

- Input: **one** EEG epoch recorded during natural-image viewing.
- Output: a 1536-d embedding that ranks held-out candidate images in a **frozen DINOv2-giant** space.
- Metric: **Top-5 retrieval accuracy** against the held-out candidate set (higher is better).
- Train and test images never overlap → the model must generalise to new images.
- Sealed test also uses **participants never seen in training** → cross-subject generalisation.

### How scoring aggregates

- **Warm-up**: pooled **single-trial** Top-5 over all test segments (public `objective.py:85-91`). The leaderboard tab
  "Warm-up Phase (update 1)" also shows Top-5 / Top-1 **subject-aggregated** columns; the top rows are saturated at 1.0.
- **Sealed**: predictions for repeated presentations of the same image are **aggregated within each
  subject before retrieval, then the subject-level results are averaged** (`competition_image.md:45`).
  The FAQ says this is comparable to NeuralBench's `test/full_retrieval/top5_acc_subject-agg`.
- So our selection metric is `top5_acc_subject-agg` on held-out Xu2025 subjects, not single-trial.

## Phases

| | Warm-up | Sealed final |
|---|---|---|
| Dates | Sep 21 → Oct 25, 2026 (ends about 01:30 IST) | Oct 28 → Nov 21, 2026 (AoE) |
| Test data | THINGS-EEG2 public test split | Alljoined 2026 cohort (hidden) |
| Hardware | research-grade, 63 ch, 1000 Hz | **Emotiv, 32 ch, 256 Hz** |
| Participants | the 10 THINGS-EEG2 subjects | **11 new people** |
| Submissions | 5 / participant / day | **1 / participant / day** (the best of a team's last five sealed submissions counts) |
| Counts for ranking | no (indicative; leakage possible) | **yes** |

Registration closed **Oct 24** (done: Codabench account, Register on the Track 1 page, form, team organisation).
Each member registers separately; quotas are individual; submissions are attributed to the team's Codabench
organisation; the team leader handles the audit, workshop presentation and prizes.

"Fact sheet" appears nowhere in the starter kit or on the site pages. What is required is a **method description**
that declares every external corpus and a compute estimate (Rules 4 and 8). The leaderboard has a
"Fact Sheet Answers → Model name" column; check the Codabench submission form for fields.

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
Our final recipe uses **only Xu2025** (no THINGS-EEG2 pre-training). Declare: REVE-base pre-training
(`brain-bzh/reve-base`) and DINOv2-giant targets.

## Submission contract

A submission is a zip with `submission.py`, weights and helper files **at the zip root** (one Python file only).

```python
class Solver(CompetSolver):
    def load_model(self, meta):   # meta: ch_names, n_chans, n_times, sfreq, chs_info, n_outputs, device, submission_dir
        ...
        return model              # must expose model.predict(X) -> (batch, n_outputs)
```

- `X` is `(batch, n_chans, n_times)` after the harness preprocessing: **120 Hz, window −0.2 → +0.8 s (120 samples)**,
  0.1–75 Hz band-pass, 50/60 Hz notch, baseline over the first 0.2 s, per-recording RobustScaler, clip ±20.
  The harness already does all of this: do not repeat it. Read `sfreq` and `n_times` from `meta`.
- `meta["ch_names"]` follows tensor-channel order: the same 32 Emotiv channels as Alljoined-1.6M. Expect `AFz`
  (the NeuralBench loader normalises `Afz`), but match names case-insensitively.
- Sealed batches are **shuffled, may mix participants, and are independent** (official FAQ). Statistics of the current
  `predict` batch are allowed, but no state or accumulated statistics across `predict` calls. Per-batch centering
  therefore gives no gain (shuffled test lost 1-2 pts) and is **not used**.
- The scorer averages the raw predictions we return. L2-normalising before averaging was worse (−0.006 mean), so
  we return raw embeddings.
- Our Solver (`submission/submission_v3.py`, inside `sealedA_s33_v3_submission.zip`) selects its 32 training channels
  **by name** from `meta["ch_names"]` (names normalised like the organisers: `removeprefix("EEG ").split("-",1)[0]`):
  exact match first, then `casefold` match with a warning; 1-4 still-missing channels are zero-filled with a warning,
  5 or more raise; names that collide after casefold raise. B=1 works (differs from the same sample in B=64 by about 1e-5, float noise).
- Inside `predict`: float32 → interpolate 120 → 200 samples → per-window per-channel z-score → clamp ±15 → REVE
  with stored electrode positions → mean over tokens → linear head (1536).
- `brain-bzh/reve-base` and `dinov2-giant` are pre-cached on the worker; only braindecode REVE is guaranteed.
  `torch`, `braindecode` and `mne` are unpinned on the worker.
- During `load_model`/`predict`: do not train, do not download competition data, do not write into the submission
  directory (`participate.md:30`).

## Limits

- Inference: full test pass in **< 3600 s on one A100** (our single-model zips took about 480 s on the warm-up).
- Storage: 15 GB per Codabench profile, shared across all uploads (a submission zip is ~260 MB). Delete archived
  submissions under Profile → Resources; a submission shown on a leaderboard cannot be deleted. A 1 GB zip failed to upload.
- Training compute: uncapped (our own quota: 2 CPU / 16 GB / 1 A100 MIG slice).

## Reproducibility audit

Top-3 per track are re-trained by the organisers from the committed config and re-scored on the sealed split;
the score must land within **±2σ** of the submitted one (`terms.md:31`, `timeline.md:19-23`). Required: method
description, training + inference code, pre-training disclosures, compute estimate (`terms.md:17,35`).
→ Keep `patches/`, `slurm/`, configs and the registry complete; see `docs/SEALED_RETRAIN.md`.

- The scoring image pins neuralbench, neuralfetch, neuralset and neuraltrain at **0.4.0** and `exca==0.5.29`. No page
  says which environment the audit uses. **Our environment is 0.3.1** (question for the organisers on Discord:
  0.3.1 or 0.4.0, and is training on the HuggingFace Xu2025 files acceptable or must data come from NEMAR `nm000134`).
- Under 0.4.0 the image task's checkpoint monitor defaults to `val/batch_inv_norm_rank_mean`; our sealed yaml sets
  `val/batch_top5_acc` explicitly. See `results/version_check/`.
- Reruns are deterministic on the same node (SEALED-A-s33 rerun bit-identical); other nodes/GPUs untested.

## Links

- Starter kit: <https://github.com/neural-interfaces26/2026-competition/tree/main/tracks/image_decoding>
- Codabench Track 1: <https://www.codabench.org/competitions/17974/>
- NeuralBench Track 1 guide: <https://facebookresearch.github.io/neuroai/neuralbench/auto_examples/biosignal_challenge_2026/plot_track1_eeg_to_image.html>
- Discord: <https://discord.gg/yZv8KqKMpH>