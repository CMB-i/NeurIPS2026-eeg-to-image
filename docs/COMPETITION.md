# Competition reference

Source: [Tracks & Data](https://neural-interfaces26.github.io/tracks.html) · [Rules](https://neural-interfaces26.github.io/rules.html) (checked 2026-10-02).
The official pages take precedence over this summary.

## Task

- Input: **one** EEG epoch recorded during natural-image viewing.
- Output: an embedding that ranks held-out candidate images in a **frozen DINOv2** space.
- Metric: **Top-5 retrieval accuracy** against the held-out candidate set (higher is better).
- Train and test images never overlap → the model must generalise to new images.
- Sealed test also uses **participants never seen in training** → cross-subject generalisation.

Because the task is single-epoch, averaging repeated trials (NeuralBench's `instance-agg`
metrics) does **not** apply to the competition score.

## Phases

| | Warm-up | Sealed final |
|---|---|---|
| Dates | Sep 21 → Oct 25, 2026 | Oct 28 → Nov 21, 2026 (AoE) |
| Test data | THINGS-EEG2 public test split | Alljoined 2026 cohort (hidden) |
| Hardware | research-grade, 63 ch, 1000 Hz | **Emotiv, 32 ch, 256 Hz** |
| Participants | the 10 THINGS-EEG2 subjects | **11 new people** |
| Submissions | 5 / participant / day | **1 / participant / day** |
| Counts for ranking | no (indicative; leakage possible) | **yes** |

## Training data (Track 1)

| Dataset | NeuralBench name | Ch | Hz | Subj | Size | Role for us |
|---|---|---|---|---|---|---|
| THINGS-EEG1 | `grootswagers2022human` | 63/128 | 1000 | 50 | 44 GB | optional extra pre-training |
| THINGS-EEG2 | `gifford2022large` (default) | 63 | 1000 | 10 | 59 GB | warm-up target; pre-training |
| Alljoined-1 | `xu2024alljoined` | 64 | 512 | 8 | 4.4 GB | fast test bed |
| **Alljoined-1.6M** | `xu2025alljoined` | **32** | **256** | **20** | 7.7 GB | **matched to the sealed test** |

Pre-training on any **public, redistributable** dataset is allowed. Every external corpus and a
compute estimate must be declared in the final method description. Closed clinical data and the
sealed split are forbidden.

## Submission contract

A submission is a zip containing `submission.py` and model weights (our current one: `weights.pt`).

```python
class Solver(CompetSolver):
    def load_model(self, meta):   # meta: n_chans, sfreq, n_outputs, device, submission_dir
        ...
        return model              # must expose model.predict(X) -> (batch, n_outputs)
```

- `X` is `(batch, n_chans, n_times)` at `meta["sfreq"]`.
- `n_outputs` is the DINOv2 embedding size (our head: **1536**).
- Our REVE wrapper stores electrode coordinates in a `bank_positions` buffer of shape
  `(n_chans, 3)`. It must match `meta["n_chans"]`:
  **63 for warm-up, 32 for the sealed phase.** One model file cannot serve both.
- **To confirm** in the starter kit: does `meta` include channel names? Is EEG pre-filtered/scaled?

## Limits

- Inference: full test pass in **< 60 min on one A100**.
- Storage: 15 GB per Codabench profile, shared across all uploads.
- Training compute: uncapped.

## Reproducibility audit

Top-3 per track are re-trained by the organisers from the committed config and re-scored on the
sealed split; the score must land within **±2σ** of the submitted one. Required: method description,
training + inference code, pre-training disclosures. → Keep `patches/`, `slurm/`, configs and the
registry complete.

## Links

- Starter kit: <https://github.com/neural-interfaces26/2026-competition/tree/main/tracks/image_decoding>
- Codabench Track 1: <https://www.codabench.org/competitions/17974/>
- NeuralBench Track 1 guide: <https://facebookresearch.github.io/neuroai/neuralbench/auto_examples/biosignal_challenge_2026/plot_track1_eeg_to_image.html>
- Discord: <https://discord.gg/yZv8KqKMpH>
