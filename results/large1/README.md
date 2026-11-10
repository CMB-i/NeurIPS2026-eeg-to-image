# WEEK1-LARGE: one seed of REVE-large on the Xu2025 subject-held-out split

Queued 2026-10-16 16:50 IST at the end of the week1 chain. Nothing was submitted to Codabench and nothing was committed.

| job | role | depends on |
|---|---|---|
| 28141 | train: `NB_SEED=33 NB_SAVE_PREDS=1 slurm/nb.sbatch eeg image --dataset xu2025alljoined_subjho -m reve_harness_large --retry` (same flags as SHO-H, with saved predictions as in SHO-H s36) | afterany 28140, the last job of the week1 chain |
| 28142 | CPU scoring: `results/week1/week1_score.py` (unchanged, `WEEK1_OUT=results/large1`), then `large_verdict.py` → `VERDICT.md` | afterany 28141 |

The ids are also in `~/week1_jobs` and `jobs.tsv`.

## What changed

The only change is `models/reve_harness_large.yaml` (a copy is in `patches/`). It is `reve_harness.yaml` with `from_pretrained_name: brain-bzh/reve-large`. No installed file was edited:

- **Model selection:** `NtReve._construct` calls `REVE.from_pretrained(name, …)`. The Hugging Face mixin reads the model's `config.json` (embed_dim **1216**, not the 1250 in braindecode's docstring; 19 heads; depth 22; freqs 5; patch 200).
- **Head:** the linear probe is sized from a dummy forward, so 1216 → 1536 needs no change.
- **Harness wrapper:** `_HarnessReveWrapper` has no width or depth constants. Its 200-sample resample equals both models' patch size, and "144 keys" is only a logged count. The real assertion is keys-before == keys-after, and reve-large also has 144 backbone keys.
- **Weights:** `brain-bzh/reve-large` revision `317531c7…` is in the shared HF cache (`~/.cache/huggingface/hub/models--brain-bzh--reve-large`). It is `model.safetensors` (1,559,929,248 B, sha256 `f519428404aab27f7db816722c7fb8c73d08daf10986c9c21b0066be9e93bb31`) plus `config.json`. Batch jobs use the same `~/.cache` on `/dgxa_home`, the same way every reve-base job has loaded its weights.
- **Downstream tools:** the export and Solver tooling (`tools/export_submission.py`, the Solvers) hard-code 512. A REVE-large submission would need new versions of those; this does not affect training.

## Checks before queueing (`dryrun_large.log`, `build_mem.log`)

- **uid:** `…950-35b9f1fd`, which did not exist.
- **Config diff vs SHO-H s33:** `brain_model_config.from_pretrained_name` and `save_test_predictions` only.
- **Real build path:** `NtReve.build_from_context` → `_HarnessReveWrapper` → `DownstreamWrapper.build`, with 32 Xu2025 channels.
  - **reve-large:** a forward on a (2, 32, 120) batch gives **(2, 1536)**, finite, with 392,002,242 trainable params.
  - **Control:** the same path with reve-base reproduces SHO-H's 70,042,626.
- **Weights load:** every checkpoint tensor matches the safetensors file (max diff 0.0).
- **Host RAM:**
  - Building reve-large peaks 2.39 GiB above reve-base (3.74 vs 1.35 GiB).
  - SHO-H jobs peaked at 11.4–11.7 GiB.
  - Worst case is therefore ≈ **14.1 GiB** (< 15 GiB, and under the 16 GiB job limit), assuming the build peak lands on top of the job's peak. After the build settles, the cost is +1.2 GiB.
- **GPU at batch 64 (CPU estimate):** params + grads + AdamW 5.84 GiB, plus saved activations 5.70 GiB ≈ 11.6 GiB, plus ~0.5 GiB CUDA context.

| slice | fits? |
|---|---|
| 1g.5gb (~4.75 GiB) | **no**: params+grads+Adam alone exceed it |
| 2g.10gb (9.6 GiB) | **no** |
| 3g.20gb / 4g.20gb (~19.6 GiB) | yes |
| full A100 40 GB | yes |

Past jobs landed on 1g.5gb or 2g.10gb 9 times out of 44 (~20%), so **expect a ~1-in-5 chance of a GPU OOM** that says nothing about accuracy.

- **Config safety:** the only job-time line in `defaults/config.yaml` belonged to the running job 28119, and its pristine backup was clean.

## Rule (single seed, full-test top5_acc_subject-agg; compared at 1e-6)

| verdict | condition |
|---|---|
| **INTERESTING** | ≥ 0.220 |
| **AMBIGUOUS** | 0.200 – 0.220 |
| **DROP** | < 0.200 |
| **MISSING** | did not finish; `VERDICT.md` gives the reason |

The baseline is SHO-H, mean 0.1888 (sd 0.0095). **A single seed never justifies adopting REVE-large. INTERESTING only justifies replicating it** (seeds 34+, ideally pinned to a ≥ 20 GB slice).

## Read on return

1. **`results/large1/VERDICT.md`:** the first line is `VERDICT INTERESTING|AMBIGUOUS|DROP|MISSING`.
2. **`results/large1/scores.csv`:** the raw row, with the train job's state, GPU slice, post-run config check and OOM flag.
3. **`logs/nb_28141.log`:** the training log, which must end with `post-run config check: 0 …`. `logs/nbcpu_28142.log` is the scoring log.

## OOM or no gain?

- **GPU OOM:** `logs/nb_28141.log` contains `torch.OutOfMemoryError: CUDA out of memory` and names the slice (`CUDA device ('… MIG 2g.10gb')`). VERDICT says "GPU OOM … NOT evidence about accuracy". This is a placement problem; rerun pinned to a ≥ 20 GB slice.
- **Host-RAM OOM:** sacct state `OUT_OF_MEMORY`, often without the `post-run config check` line, because SIGKILL skips the trap. The next nb.sbatch restores the config backup. VERDICT says "host RAM OOM".
- **No gain:** sacct COMPLETED, `post-run config check: 0`, a numeric score, and VERDICT DROP or AMBIGUOUS. This is real (single-seed) evidence.

## Timing

- **Start:** 28141 starts only after 28140, so it depends on how far the week1 chain and its gated extension get. Roughly Oct 18–21.
- **Run time (estimate, unverified):** compute per sample is ~5.6× reve-base ((1216/512)² for the projections). That suggests **~8–11 h on a 3g/4g.20gb slice** (SHO-H took 1h53 there), comfortably under nb.sbatch's 3-day limit.
- **Finish:** probably before ~Oct 23, but not guaranteed if the extension gates open and slow slices are assigned.
