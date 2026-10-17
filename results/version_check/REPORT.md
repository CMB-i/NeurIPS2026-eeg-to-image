# Version check: Discord claims, neuralbench 0.4.0, Solver v3

Checked 2026-10-15, CPU only. Nothing was installed or upgraded: the `neuralbench` env still shows 0.3.1 for all four neuro* packages. No job was submitted or cancelled, nothing was committed or uploaded to Codabench, and no installed file or Solver was changed.

**Sources**
- Official repo: a shallow clone of `neural-interfaces26/2026-competition` at `a66bc23` ("DOC Neuralbench 4.0", 2026-10-14), in `~/tmp/kit`. Our own `~/starter_kit` is older (`2067faf`, 2026-10-02) and was not touched.
- Website: the Rules, Tracks and Participant-guide pages, read through WebFetch (that tool summarises pages, so website wording below is paraphrased unless quoted).
- Packages: neuralbench/neuralfetch/neuralset/neuraltrain sdists at 0.4.0 and 0.3.1, in `~/tmp/nb040` and `~/tmp/nb031`, extracted to `~/tmp/x040` and `~/tmp/x031`.
- The file-by-file 0.3.1 → 0.4.0 diff is in `PACKAGE_DIFF.md`, with the raw diffs in `diffs/`.

## Recommendation: (i), with an audit caveat

**For what our model sees at inference, 0.4.0 changes nothing that matters.** Under 0.4.0, the official pipeline feeds `predict` exactly what SEALED-A was trained on:
- 120 Hz, −0.2 → +0.8 s, 120 samples, 32 channels
- 0.1–75 Hz band-pass, 50/60 Hz notch, baseline over the first 0.2 s
- per-recording RobustScaler, clip at ±20

The parameter values are the same, and the window, baseline, scaler and clamp code is byte-identical. Solver v3 handles the stated input correctly. No retrain or separate 0.4.0 env is needed for the submission.

**Caveat: the audit.** The audit reruns our training "from the committed config", but no page says in which environment. Our committed `patches/env.yml` and `patches/pip-freeze.txt` pin 0.3.1. If auditors used 0.4.0 instead, three things would differ:
1. The image task's checkpoint monitor silently changes from `val/batch_top5_acc` to `val/batch_inv_norm_rank_mean`. Our yaml does not set it, so the selected epoch could change.
2. Xu2025 is downloaded from NEMAR BIDS with a new events-table loader. I could not measure whether segment counts or splits change.
3. Our neuralfetch patch no longer applies. It is redundant there, because 0.4.0 contains the same collision rule.

Whether our pipeline reproduces under 0.4.0 is **(iii) cannot tell** without a NEMAR download. Possible actions (not taken, since this check is read-only):
- Set `trainer_config.monitor: val/batch_top5_acc` explicitly in the committed SEALED config.
- State the 0.3.1 environment in the method description.
- Optionally, run a separate CPU dry-run under 0.4.0 to count Xu2025 segments.

## 1. Discord claims vs official sources

| claim | verdict | where | paraphrase |
|---|---|---|---|
| (a) 120 Hz, 120 samples, −0.2..+0.8 s, already filtered, baseline-corrected, robust-scaled and clipped by the harness | **CONFIRMED** | `codabench/pages/scientific_faq_image.md` ("What does the model receive?"); `neuralbench/tasks/eeg/image/config.yaml` v0.4.0 (`start: -0.2`, `duration: 1.0`, `neuro.baseline: [0.0, 0.2]`); `defaults/eeg/config.yaml` v0.4.0 | The FAQ says 1-s epochs from −0.2 to +0.8 s, resampled to 120 Hz, with NeuralBench's filtering, baseline correction, robust scaling and clipping, invoked by `image_studies.py`. "120 samples" is not written out but follows, since `meta["n_times"]` = `X.shape[-1]` = 1.0 s × 120 Hz. **Stale docstring:** `image_studies.py` still says "1.2-s epochs (−0.2 → 1.0 s)"; the config it loads says 1.0 s. |
| (b) `meta["ch_names"]` holds the 32 Emotiv names in tensor order | **CONFIRMED** | FAQ (same section); `benchmark_utils/nb_task.py` `_channel_names` and `load_task` | The sealed set uses "the 32-channel Emotiv montage and channel names of Alljoined-1.6M". The code builds `ch_names` from the neuro extractor's name → column map, sorted by column, so it follows tensor order. Exact spelling or casing of the sealed names is not stated (see Could not verify). |
| (c) Sealed batches are shuffled, may mix participants, and are independent | **CONFIRMED** (by the FAQ) | FAQ "Is Track 01 sequential?…"; `tracks/image_decoding/README.md` | "Each epoch is an independent retrieval query. Sealed examples are shuffled, and a batch may mix participants"; batch order, composition and size are not part of the contract. Note that the *public* adapter does not shuffle test windows itself (`nb_task._make_loaders` shuffles train only), so the shuffling must happen in private sealed staging. |
| (d) The FAQ allows statistics of the current batch but no state across calls | **CONFIRMED** | FAQ (same answer); track README | "Statistics from the current `predict` batch are permitted… A model must not retain state or accumulated statistics across `predict` calls, nor assume adjacent epochs belong to the same participant." |
| (e) The official stack and the audit use neuralbench and neuralfetch 0.4.0 and replay each team's committed environment | **Partly confirmed.** Stack: CONFIRMED. Audit using 0.4.0: NOT FOUND. Environment replay: NOT FOUND (the documents say *configuration*). | `requirements.txt` (scoring Docker image) and `image_studies.py` `requirements`: `neuralset==`, `neuralfetch==`, `neuraltrain==`, `neuralbench==0.4.0`, `exca==0.5.29`. Terms Rule 7 and the website Rules page. | The scoring image pins all four neuro* packages at 0.4.0. The audit "re-run[s] your training pipeline from the committed config(uration)". No document mentions an environment, Docker or requirements for the audit. The site's only "container" sentence is about the 60-minute inference limit. The participant guide says "NeuralBench 0.4.0 is required" only for Tracks 02/03. |

**Other official facts**
- **Pinned versions** (scoring image, `requirements.txt`): neuro* packages 0.4.0, `exca==0.5.29`, `benchopt>=1.10`, `nemar-py>=0.3.1`. **`torch`, `braindecode` and `mne` are unpinned.** The Dockerfile uses Python 3.12-slim with torch from the PyTorch `cu130` wheel index.
- **Audit:** the top 3 per track, after Nov 21. Organizers rerun the training pipeline from the committed configuration and rescore against the sealed split. Scores within ±2σ of the submitted number stay on the prize roster (Terms Rule 7; `timeline.md`). Finalists must provide the materials the audit needs.
- **"Fact sheet":** the term appears nowhere in the repo or on the site pages checked. What is required is a **method description** that declares every external corpus and a compute estimate (Rule 4). To be announced at NeurIPS, a team must pass the audit and submit a method description, training and inference code, and pre-training disclosures (Rule 8).
- **Deadlines** (`timeline.md`, Terms, Rules page):
  - Warm-up: Sep 21 – Oct 25, 2026, 5 submissions per day.
  - Sealed final: Oct 28 – Nov 21, 2026 AoE, 1 submission per day; the best of the team's last five sealed submissions counts.
  - Audit: after Nov 21.
  - Ceremony: Dec 11–12, NeurIPS (Sydney).
  - Registration: open until Oct 24 (website).
  - Limits: inference under 60 min on one A100, 15 GB of storage per profile.
- **Sealed cohort:** 11 new participants, recorded at 256 Hz with the same 32-channel Emotiv montage. Output is a (B, 1536) DINOv2-giant embedding. The sealed key is Top-5 after averaging repetitions within each participant and image; per the FAQ, it is comparable to NeuralBench's `test/full_retrieval/top5_acc_subject-agg`.

## 2. 0.4.0 vs pristine 0.3.1

Versions available alongside neuralbench 0.4.0: **neuralfetch 0.4.0, neuralset 0.4.0, neuraltrain 0.4.0**. neuralbench pins `~=0.4.0` for all three.

**Baseline check:** I diffed against the 0.3.1 sdists. The first-generation `.bak` files and `~/main.py.pre-ckpt` are byte-identical to them.

| area | 0.4.0 vs 0.3.1, in plain words |
|---|---|
| Sampling rate | Unchanged (120 Hz). The value moved from `defaults/config.yaml` to the new `defaults/eeg/config.yaml`. |
| Window | Unchanged: `start −0.2`, `duration 1.0`, giving 120 samples. |
| Filtering | Unchanged values: 0.1–75 Hz band-pass, 50/60 Hz notch. The code moved into `_band_filter` with `picks="all"` (EEG is already picked, so the output is the same) and the same `skip_by_annotation`. **New:** it raises if the FIR is longer than a recording (33 s for 0.1 Hz at 256 Hz). Our shortest Xu2025 recording is 255 s. |
| Baseline | Unchanged: `[0.0, 0.2]` relative to the window start, i.e. −0.2..0 s. `_get_timed_array` is byte-identical. |
| Scaling | Unchanged: RobustScaler fitted on each whole recording after resampling. |
| Clipping | Unchanged: ±20, applied per window after the baseline step. |
| REVE input path | `_ReveWrapper` is unchanged, so our `_HarnessReveWrapper` subclass still fits. Position-bank lookup is now case-insensitive; all 32 Xu2025 names already matched exactly (no "Dropping … channel(s)" warning in any log), so the build is the same. A new opt-in `min_temporal_samples` zero-pad exists (we don't use it). |
| Split | The `PredefinedSplit` code and the Xu2025 split parameters are identical. **The Xu2025 loader is rewritten:** NEMAR BIDS `nm000134` v1.0.3 replaces HuggingFace, events come from `*_events.tsv`, rows with no image (`stim_file` n/a) are dropped, and the subject-8 workaround is removed. The resulting split membership is unmeasured. |
| Collision fix (PR #276) | **Included verbatim** (`start.duplicated(keep=False)` → drop). Note that 0.4.0 checks collisions *before* dropping non-image markers. |
| Metric | `top5_acc_subject-agg` is still produced by the byte-identical `TestFullRetrievalMetrics`. The headline metric becomes `inv_norm_rank_mean`. **Checkpoint monitor: `val/batch_top5_acc` → `val/batch_inv_norm_rank_mean`.** Several rank and top-1/top-10 metrics were removed. |
| Seeds | Unchanged: `data.seed 33`, grid 33/34/35, `pl.seed_everything` as before. |
| Loss | `ClipLoss` is unchanged; a new `DistributedClipLoss` subclass is used only under DDP. |
| Defaults | Same epochs, patience, batch size and precision. New knobs (`max_neuro_hours_per_epoch`, `stream_by`, `val/test_batch_size`, `*_shuffle`, `drop_incomplete`, `unfreeze_at_epoch`, spaces, LP-FT presets) default to old behaviour. The image target is the same (DINOv2-giant, layer 0.6667, mean); its cache backend changed from `MemmapArrayFile` to `MemmapArray`. |
| `utils.py`, `datasets/xu2025alljoined.yaml`, `defaults/grid.yaml` | Byte-identical. |
| Challenge code (Solver, CompetSolver, `image_studies.py`) | **Not in any neuro* package.** It lives only in the competition repo. Compared with our 2 Oct starter kit, the official kit's changes to `base_solver`, `objective` and `nb_task` add subject-aggregated scoring and Track 02/03 streaming docs. The Track 01 `predict` loop is otherwise unchanged. |

**Do our patches apply?** I replayed them in chain order on a copy of pristine 0.4.0. As a control, the same chain on 0.3.1 reproduces our installed files.
- **Apply:** all neuralbench patches, including the harness → aug1 stack on `model_factory.py` (with fuzz and offsets).
- **Fail (1/1 hunk):** `neuralfetch_studies_xu2025alljoined.py.diff`. It is redundant on 0.4.0.
- The image-config patch applies but leaves the new monitor in place.
- `patches/neuralbench_defaults_config.yaml.diff` is stale: it lacks `limit_train_batches: 6000`.
- "Applies" means `patch` succeeded. I did not run the patched 0.4.0 code.

## 3. What SEALED-A was trained on

Sources: resolved config and log from `~/audit_backups/sealedA_s33_25919/` (`config.yaml`, `nb_25919.log`), the `models/reve_harness_sealed_a.yaml` copy (sha256 `d9f0bde1…6ffe`), and the 0.3.1 sources.

| | training sample |
|---|---|
| Raw data | Xu2025 HuggingFace EDFs at 256 Hz, 32 EEG channels, through neuralfetch 0.3.1 with our collision patch |
| Per recording | notch 50/60 Hz → band-pass 0.1–75 Hz → resample to **120 Hz** → RobustScaler (fit on the whole recording) |
| Per window | −0.2 → +0.8 s (`start −0.2`, `duration 1.0`) → subtract the mean of the first 0.2 s (`baseline [0.0, 0.2]`) → clip ±20 |
| Tensor | **(B, 32, 120)** (log: `Neuro shape: torch.Size([64, 32, 120])`). Channel order: Cz, FCz, **AFz**, Fp1, F5, F1, CP5, CP3, CP1, P1, P3, P5, P7, PO7, PO3, O1, Pz, POz, Oz, O2, PO4, PO8, P8, P6, P4, P2, CP2, CP4, CP6, F2, F6, Fp2 |
| `_HarnessReveWrapper` (in the model) | Linear interpolation of the time axis from 120 to **200 samples** (`F.interpolate`, `align_corners=False`), which is effectively 200 Hz over the same 1.0 s. Then a per-window, per-channel z-score (population std, eps 1e-6) → clip ±15 → REVE-base with fixed bank positions → mean over tokens → Linear(512 → 1536). |
| Not used | `models/reve.yaml`'s own 200 Hz / 0.5–99.5 Hz / StandardScaler / clamp 15 extractor settings. `reve_harness*` does not carry them, so the task defaults apply. |
| Training | ClipLoss (`norm_kind y`, not symmetric); AdamW lr 1e-4, wd 0.05, OneCycle; 5 epochs × 6000 steps; seed 33; `precision 32-true`; monitor `val/batch_top5_acc` (best epoch 4) |

**Equal to what `predict` receives under (a)?** Yes. The window, rate, sample count, filters, baseline, scaler and clip are identical, and the in-model resample and z-score are part of the shipped Solver.

**Does the 0.4.0 harness feed the same thing?** Yes for preprocessing: same values, and identical or equivalent code. The only open differences are the data itself (the private sealed cohort through its own loader, and Xu2025 via NEMAR for anyone rebuilding training data) and channel-name casing.

## 4. Solver v3 on the stated input

Script: `results/version_check/solver_v3_stated_input.py`; output in `solver_v3_stated_input.log`.

The Solver is `submission/submission_v3.py`, which is byte-identical to `submission.py` inside `sealedA_s33_v3_submission.zip`. The weights are `~/submission_sealedA_s33_v3/weights.pt`, sha256 `9ad46339…a9c` (the same as in the zip). Training `ch_names` come from the weights. Preprocess settings: `n_times 200`, `clamp 15`, `eps 1e-6`.

**Input:** simulated, 32 channels, 120 Hz, n_times = 120. The values are clipped heavy-tailed noise plus a common evoked shape, baseline-corrected. `ch_names` were shuffled with seed 0 and `AFz` was given as `"Afz"`.

| check | result |
|---|---|
| Output shape and dtype (B = 64 / 3 / 1) | (64, 1536), (3, 1536), (1, 1536), float32 |
| NaN / inf | none for any batch size |
| Channel matching | `Afz` → `AFz` matched by casefold with one printed warning; 0 missing. Shuffled + `"Afz"` vs training order with exact names: **max diff 0.0** (selection is by name) |
| B=1 vs the same sample inside B=64 | max diff **2.1e-6** (row 0), 1.6e-6 (row 17), 5.4e-6 (row 63) on output norms of about 23–28, i.e. float32 batching noise; not bit-identical |
| B=3 vs first 3 rows of B=64 | max diff 2.9e-6 |
| Same call twice | bit-identical |
| Reads `meta`? | `ch_names`: **yes**, used for selection. `sfreq` and `n_times`: read **only for a warning** if the window isn't about 1.0 s (meta at 256 Hz / 256 samples gave identical output). The time axis is resampled from `X.shape[-1]` to the trained 200 samples, so nothing is hard-coded to 120. `n_outputs` is checked against the head width. |
| Different input length (256 samples) | (64, 1536), finite |
| Runtime | 18 s wall, 2.2 GB RSS |

Earlier real-data evidence (`results/solver_v3/v3_casefold_test.log`, SEALED-A s33 weights, two real Xu2025 test batches) showed v3 vs NeuralBench max diff 0.0, `"Afz"` vs exact 0.0, and a 63-channel `"EEG X-REF"` shuffle at 0.0. The duplicate-after-casefold and >4-missing-channel cases raise.

**Caveat:** the test ran with braindecode 1.8.1 and torch 2.6.0, and without benchopt (so the base class fell back to `object`, as designed). The scoring image does not pin braindecode or torch.

## Could not verify

- **Xu2025 under 0.4.0** (NEMAR nm000134 was not downloaded): segment counts, split membership, the `trial_type` values, onset agreement with the HuggingFace EDFs, and the effect of the new `stim_file` filter and the collision-before-filter order.
- **Sealed channel-name spelling and casing**, and whether NEMAR BIDS names match our training names. v3 tolerates case differences and up to 4 missing channels.
- **How the sealed staging shuffles and batches.** The public adapter doesn't shuffle test windows; the FAQ says sealed examples are shuffled.
- **Which environment the audit uses** (0.3.1 per our committed env, or the 0.4.0 scoring image). No official document says.
- **Solver v3 in the actual scoring image** (unpinned newer braindecode/torch, CUDA, the real `CompetSolver`). Only CPU with braindecode 1.8.1 was tested.
- **Whether patched 0.4.0 runs end to end, and whether exca cache UIDs are reused.**
- **The Codabench Track 01 page** (codabench.org/competitions/17974) was not fetched; I used its source `competition_image.md` in the repo instead.
- **Website wording.** Rules, Tracks and Participant-guide content came through a summarising fetch; only short phrases are verbatim.
