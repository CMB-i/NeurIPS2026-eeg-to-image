# Post-deadline plan: dynamic UBP (A) and multimodal targets (B)

Scoping only. Written 2026-11-22. Nothing was run, submitted, or edited to produce this.
All numbers below come from earlier runs on this account. Estimates are marked **(est.)**.

## Reference points (measured)

| Item | Value |
|---|---|
| Baseline | sealedA s33. Training uid …923-d69579ce; predictions from eval-only …1041-84340707. px_eval on the sharp 200-way gallery with 800 queries: **top-5 0.3563, top-1 0.1412**. |
| Static UBP k51, seed 33 (uid …968-c0ac2c2a) | Sharp gallery: top-5 **0.2400** (−0.116, 95% CI [−0.149, −0.085]). Blurred gallery: 0.3900. |
| P1 bank loss, seed 33 (uid …963-0254424a) | Sharp top-5 0.3400 (−0.016, 95% CI [−0.041, +0.009]). |
| Seed-to-seed control | A 0.5·s33 + 0.5·s34 blend scores +0.005 [−0.013, +0.023] top-5. This is roughly the noise floor of one paired comparison. |
| DINOv2-giant feature throughput | 2978 s for 16,740 images on a MIG 2g.10gb slice (about 5.6 img/s). Compute-bound, so the encoder forward pass is the cost, not the blur. |
| sealed_a training wall-clock | 4,868 s for d69579ce (slice not logged). 8,793 s for UBP k51 on 2g.10gb. About 2 h 40 min of job time for the P1 run on 2g.10gb. |
| Feature caches present | Under `HuggingFaceImage._get_data,v6/`: sharp …707b728a with 34,440 entries; **k51 …00413c10 with 16,740 entries (complete)**; **k45 …6ea31ec1 with 2,160 entries (partial, from the cancelled job)**; k57 not computed. |
| Data path | `neuralbench/data.py:143 class Data` has exactly **one** `target` extractor (plus `neuro`). Batch size is 64. |

---

## TASK A: dynamic UBP

### A1. What would have to change

The key design decision is **not to touch the data path**.
- `Data` supports only one target extractor. Adding three extractors would need changes to `data.py`, segmenter keys and dataloader collation, and would invalidate the cache uid for everything.
- Instead, keep `data.target` = **sharp** (the existing cache …707b728a, unchanged uid path). Look up the blurred alternatives inside the training step from precomputed `.npy` banks, indexed by image id.
- The image id comes from `batch.segments[i].trigger.filepath`, the same parser the AUX-CONCEPT patch used (`concept_labels_from_segments`, saved in `~/aux_concept/auxc_pl_module.diff`).

| File | Change | Size (est.) |
|---|---|---|
| `neuralset/extractors/image.py` | Re-apply `~/ubp_test/final_image_blur.diff` **only for the feature-bank job**, then restore. The training run does not need it. | patch exists |
| new script, e.g. `~/post_deadline/ubp_dyn/feat_banks.py` | Same pattern as `~/ubp_test/feat_blur.py`. Finish k45 (the cache resumes from 2,160 entries), compute k57, and dump `bank_blur_k{45,51,57}.npy` in `~/smooth_test/bank.npy` order. Load only **one** DINO model copy: two copies OOM'd on 2g.10gb. | ~80 lines, mostly reused |
| `neuralbench/pl_module.py` | (1) `BrainModule(ubp_dyn=...)` loads the level banks onto the GPU: 3 × 16,540 × 1536 fp32 = **305 MB**, or 203 MB for two levels. (2) Per-sample EMA state: a plain tensor `sim_ema[n_subjects, 16540]`, initialised to 1, γ=0.3, keyed by (`batch.data["subject_id"]`, image id). Do **not** register it as a buffer, so the state_dict and the 146-key export contract stay unchanged. (3) In `_run_step`, train steps only: compute the diagonal similarity of `loss_pred` against the **current** per-sample target, update the EMA, take the batch mean ± z·std (z=1.96, ddof=1), choose a level per row, replace `loss_true` rows with the chosen bank rows, then call the unchanged `self.loss`. Val, test and predict are untouched. | ~70 lines |
| `neuralbench/main.py` | Safety check mirroring AUX-CONCEPT / P1: env var `NB_UBP_DYN=1` must agree with `dummy.ubp_dyn`; refuse combination with RKD-1 or the bank loss; eval-only forces it off. | ~15 lines |
| new `neuralbench/models/reve_harness_sealed_a_ubpdyn.yaml` | `reve_harness_sealed_a.yaml` + `dummy: {ubp_dyn: <variant>}`, which gives a new uid. | new file |

**Loss call site.** This is the single line `pl_module.py:252`, `loss = self.loss(loss_pred, loss_true)` in the current `.orig.20261121b` copy. The level selection must happen **before** it, and only for `step_name == "train"`.

**GPU hours for the missing banks.** Measured at 5.6 img/s on 2g.10gb:
- k45: about 14,580 remaining images → **≈ 43 min**.
- k57: 16,740 images → **≈ 50 min**.
- Total about **1.6 GPU-h on 2g.10gb**.
- On 3g.20gb / 4g.20gb, about **1.0–1.2 h / 0.8–0.9 h (est.)**. These scale with compute slices; not measured.
- If the sharp-anchored design below is used, **k57 may not be needed at all**: about 0.7 h on 2g.10gb for k45 only, or **0 h** if the levels are just {sharp, k51}.

### A2. Design for the sharp-gallery mismatch

Facts that drive the design:
- **The hidden gallery is sharp.**
- **Training mostly on blurred targets was strongly negative** (−0.116).
- In the UBP code, the "medium" level is the one used for most samples. With z=1.96 on a roughly normal batch distribution, only about 5% of rows fall outside the bounds. So in UBP's own scheme about 95% of training targets are kernel 51. That is effectively our losing static k51 run.

**Proposed variant "sharp-anchored dynamic UBP" (UBP-D1):**

| Per-sample state (EMA of diagonal sim vs batch bounds) | UBP code | UBP-D1 (proposed) |
|---|---|---|
| above upper bound (confident) | k45 (less blur) | **sharp** |
| within bounds (the ~95%) | k51 | **sharp** |
| below lower bound (uncertain, ~2.5%) | k57 (more blur) | **k51** (cached) |

- This needs **no new feature banks**: sharp and k51 are both complete.
- It keeps validation, checkpoint selection and test on sharp targets, as today.
- A second, stronger variant, **UBP-D2**, replaces the hard switch with a soft blend: target = normalise((1−β)·sharp + β·k51), with β = sigmoid((lower_bound − ema)/std). β ranges from about 0 for confident rows to about 1 for very uncertain rows. Still no new banks.
- Run D1 first. It is the most faithful to the code's selection logic while respecting the sharp gallery.

**What could go wrong**

1. **The effect is too small to measure.** D1 only changes about 2.5% of training targets, so the expected effect is tiny. With a single-seed CI half-width of about 0.025 top-5, a real but small gain will read as "no difference". That is a valid null result, not a bug.
2. **Our inputs are much noisier than UBP's.** UBP's uncertainty is computed on **trial-averaged** EEG (`train_avg: True`). Ours is single-trial windows, with a few windows per (subject, image) per epoch, so the EMA gets only about 10–15 updates per key over 5 epochs.
   - The "uncertain" set may mostly reflect trial noise rather than image–EEG mismatch.
   - Mitigation: log the fraction of rows per level and the EMA distribution each epoch. Without a CSV logger, print to stdout as `[NB_BANK]` did. Abort the analysis if the "below" set is not stable across epochs.
3. **Batch statistics are noisy at B=64.** Bounds from 64 rows are noisy. UBP used batch 1024. Option: compute bounds over a running window of the last N batches.
4. **Unmatched loss setup.** UBP uses a symmetric CE with learned temperature; we keep our asymmetric `ClipLoss(temperature=False)`. That's deliberate, to change one variable at a time, but it means we are not testing "UBP as published".
5. **Target-swap bug risk.** Replacing `loss_true` rows breaks the invariant that the `y_true` saved for metrics equals the data target. Swap only the loss input, never the `y_true` returned for metrics or saved predictions.
6. **Multi-GPU state** is not an issue: we run one process.

### A3. Matched-seed protocol and pass bar

- **Training:** `NB_SEED=33 NB_SAVE_PREDS=1 NB_UBP_DYN=1` → repo `slurm/nb.sbatch eeg image -m reve_harness_sealed_a_ubpdyn --retry`. No `--dataset`, no `--force`, nodes unpinned. Everything else is identical to `reve_harness_sealed_a`: all 20 subjects, AdamW lr 1e-4 wd 0.05, OneCycleLR, 5 × 6000 batches, `ClipLoss(norm_kind="y", temperature=False, symmetric=False)`, checkpoint chosen on `val/batch_top5_acc`. Gate the job on `job.pkl` reporting success.
- **Before submitting:**
  - CPU tests in the AUX-CONCEPT style: OFF path bit-identical to `.orig`; ON path finite.
  - Level fractions are logged.
  - Baseline uids d69579ce / 70dc0f6e are unchanged.
  - The new uid is absent.
  - Baseline checkpoint sha256s recorded.
- **Eval:** px_eval protocol, window mode: L2-normalise each window, sum per (subject, image), normalise; 800 queries; 200-way **SHARP** gallery (DINOv2-giant sharp features of the 200 test images, looked up by image id). Paired bootstrap with 2,000 resamples vs sealedA s33 (0.3563 / 0.1412). The blurred gallery may be shown only as a labelled diagnostic.
- **Pass bar:**
  - **(i)** s33: top-5 diff > 0 **and** the 95% CI lower bound > 0. Given the noise floor, that means about ≥ +0.025.
  - **(ii)** top-1 diff not significantly negative.
  - **(iii)** Replicate on seed 34 against sealedA s34 (`sealedA_s34_uid`, top-5 0.3538) with the same sign, before any submission discussion.
- **Afterwards:** restore installed files from the `.orig` backups and re-check the baseline sha256s.

---

## TASK B: multimodal targets

### B1. What we already have

| Modality | Status on this account |
|---|---|
| Concept labels | **Yes.** `experiment_metadata_categories.parquet` gives `category_num == image_id // 10` for all 16,540 training images (verified 2026-11-20). The label parser `concept_labels_from_segments` (trigger filepath → id//10, raises on id ≥ 16540) is in `~/aux_concept/auxc_pl_module.diff`; it is not installed. |
| Concept **names** (text) | **Yes**, the same parquet `category_name`. 1,654 training names (e.g. aardvark, abacus) and 200 test names (e.g. aircraft_carrier, antelope). **The two sets are disjoint (overlap 0).** There are also 8 super-categories and 69 minor categories; every test super-category also appears in training. |
| Captions / free text | **None.** Nothing caption-like under `~/neuralbench_storage/data`. `THINGS-images/` has the THINGS image folders but no caption files. |
| Depth / edge maps | **None** on disk. OpenCV is not installed; torchvision 0.21 and kornia-free torch ops could produce Sobel edges. |
| HF cache (`~/.cache/huggingface/hub`) | Only `brain-bzh/reve-base`, `brain-bzh/reve-large`, `facebook/dinov2-giant`, and the `Alljoined-1.6M` dataset metadata. **No CLIP, text-encoder or depth model is cached.** |
| Network (login node, HEAD requests only, nothing downloaded) | `huggingface.co` → 200, `github.com` → 200. Downloads look possible from the login node. Whether compute nodes have outbound network was not tested. Plan to download on the login node and run offline. |
| Python packages (neuralbench env) | `transformers 5.17.0`. **No** `open_clip`, `clip`, `sentence-transformers`, `timm` or `opencv`. CLIP text encoding is possible through `transformers.CLIPModel`/`CLIPTextModel` once weights are downloaded. |

### B2. Cheapest per-modality design that fits our recipe

Note: our recipe fine-tunes REVE fully. The trainable encoder parameters in the AUX-CONCEPT tests show it is not a frozen encoder.

**B-text1: a CLIP-text head with a separate contrastive loss.**
- **Text targets (offline, once):** encode `"a photo of a {category_name.replace('_',' ')}"` for 1,654 training and 200 test concepts with one CLIP text encoder (e.g. `openai/clip-vit-large-patch14`, text embedding size 768).
  - About 1.7 GB download for the full checkpoint; I'd load only the text tower.
  - Encoding takes well under 1 min on CPU.
  - Save `~/post_deadline/text/text_emb_{train,test}.npy` (≈ 5.6 MB total).
- **Model:** a second head `text_head = Linear(512, 768)` on the **same mean-pooled 512-d REVE features** as the 1536-d image probe. This is exactly the AUX-CONCEPT placement, keyed `text_head.weight` / `text_head.bias` on `BrainModule`, so it is dropped by the `best.ckpt → *_load.pt` step and the 146-key export contract is unaffected.
- **Loss:** L = ClipLoss_img(probe(emb), DINO) + λ · ClipLoss_text(text_head(emb), T[concept]).
  - Use a separate `ClipLoss(norm_kind="y", temperature=False, symmetric=False)` instance.
  - Mask in-batch negatives that share the same concept. At B=64 over 1,654 concepts, about 1.2 colliding pairs per batch (est.).
  - λ: pick so the text term's gradient is about 0.1× the image term's on a probe batch, as was done for RKD.
- **Why this differs from the failed AUX-CONCEPT CE:** the CE head learned 1,654 one-hot classes that **cannot** describe the 200 disjoint test concepts. CLIP-text space places unseen concepts (antelope, banana) near related training ones, so in principle the shared encoder learns semantics that transfer across the concept split. The inference path is unchanged: the hidden gallery is DINO image features, and the text head is a training-only regulariser.
- **Files:**
  - `neuralbench/pl_module.py`: head, label → text lookup (reuse `concept_labels_from_segments`), text loss, logging of both terms; ~60 lines.
  - `neuralbench/main.py`: safety check `NB_TEXT=1` ↔ `dummy.text` (eval-only forces off); ~15 lines.
  - New yaml `reve_harness_sealed_a_text.yaml`.
  - New offline script `~/post_deadline/text/encode_text.py`.
  - No data-path change and no feature-cache change.
- **Cost:** text encoding is negligible (CPU). Training overhead is one 512×768 matmul and a 64×64 score matrix per step; GPU memory +~10 MB. Wall-clock about the same as the baseline (est.).

**Deferred (more expensive) modalities**
- **Edge:** Sobel/Canny-like edges on the GPU, then DINOv2-giant embeddings of the edge images. That's another ~50 min bank on 2g.10gb, plus a third head.
- **Depth:** needs a depth model download (e.g. Depth-Anything-small/base), depth inference over 16,740 images, then a DINO embedding of the depth maps. That's two passes, ≈ 1.5–2 GPU-h on 2g.10gb (est.).
- Both need the image-patch hook re-applied for the bank job. Only worth it if B-text1 shows a signal.
- **Uncertainty-weighted similarity across modalities** (CognitionCapturer/Pro) only matters once more than one auxiliary modality exists. Skip it for the first run.

**Risks**
1. **Same failure mode as AUX-CONCEPT.** Pulling the shared encoder toward concept-level semantics can hurt instance-level discrimination among the 200 test images, which is what top-5 rewards. The aux-CE head lost.
2. **Prompt dependency.** Concept names are short and ambiguous (e.g. "bat", "chest"). The prompt template matters, and only one template should be used in a first run: no tuning on the test set.
3. **Wrong λ.** A λ set too high dominates. Calibrate it from gradients on training batches only.
4. **Download needed.** The run needs a model download (user approval required). It must be cached on the login node before any job, because compute-node network is untested.
5. **Test-name leakage.** Test concept names must never enter training. They are only used for an optional diagnostic text-retrieval score.

### B3. Matched-seed protocol and pass bar

This is identical to A3. The only changes: the variant yaml `reve_harness_sealed_a_text`, env var `NB_TEXT=1`, and the same CPU tests (OFF path bit-identical, head keys dropped by the `*_load.pt` step and `tools/export_submission.py` succeeds, labels < 16540, text-embedding rows match concept ids).
- **Primary:** px_eval, sharp 200-way, 800 queries, paired bootstrap vs sealedA s33 0.3563 / 0.1412.
- **Pass bar:** top-5 CI lower bound > 0 on s33, top-1 not significantly negative, then the same sign on s34 vs 0.3538.
- **Optional diagnostic, not a pass criterion:** 200-way text retrieval of `text_head` outputs against the 200 test concept embeddings.

---

## Which first

I would run **B (B-text1) first**:
- **It costs less.** It needs no new image-feature banks and no data-path or extractor change. It reuses the AUX-CONCEPT plumbing, which has already passed a full CPU test suite.
- **It's not a re-test of a failed idea.** It targets the one structural gap our recipe has never addressed: the 200 test concepts are disjoint from the 1,654 training concepts. A is close to re-testing a direction that has already failed twice: static k51 was −0.116, and the sharp-anchored version that avoids that failure only alters about 2.5% of training targets, so its expected effect is likely below what a single-seed CI can resolve.
- **The caveat:** B also needs one approved model download (a CLIP text tower), and its closest precedent (the aux-concept CE head) lost. Treat it as a cheap, informative test, not a likely win.

**First-run time estimates (est.):**
- **B on a 3g/4g slice:** ~1 h of CPU-side setup and tests, plus about **1.4–1.8 h** of training (sealed_a baseline 81 min; SHO-H aux runs on 3g/4g took 1 h 43 min – 2 h of job time), plus ~10 min test/eval. Total ≈ 2.5–3 h.
- **B on 2g.10gb:** about **2.5–2.7 h** of training (UBP 2 h 27 min of training, P1 about 2 h 40 min of job time), so ≈ 3.5–4 h total.
- **A (UBP-D1, no new banks):** the same as B plus about 0.5 h of extra implementation and tests. With k45/k57 banks as well, add ≈ 0.8–1.2 h (3g/4g, est.) or ≈ 1.6 h (2g.10gb) of feature extraction first.
