# norm_check: teammate weights.pt identity + L2-norm before subject aggregation

2026-10-16. Read-only except this folder. Nothing submitted, queued, cancelled, committed or installed.
Login node, `nice`, torch 8 threads, conda env `neuralbench`.

Files here: `inspect_weights.py` + `.log` (A), `teammate_pair.log` (A extra), `norm_eval.py` (B),
`SHO-H-s3{3,4,6}.{log,json,time}` (B, one invocation per run).

## A. What is the teammate's weights.pt?

There are **two** teammate files, with the same Solver (`submission.py`, `diff` identical) but **different weights**:

| file | size (B) | sha256 | date |
|---|---|---|---|
| `~/adi_sub/weights.pt` (registry B04 checkpoint) | 280,470,990 | `b9cea7d5099cbfe1815e35db88c8e1c703465f1ddd779899d9c98777aa1a2796` | Oct 2 |
| `~/teammate_sub/reve_full/weights.pt` | 280,470,990 | `4b506159789fa45f749016846dbbe3df0644f5f647baeaa052e55187e6646d1f` | Oct 16 |

The two files are structurally the same:
- Flat dict, 146 tensors, all float32, 70,106,303 parameters, **no nested dicts, no non-tensor entries**.
- Prefixes are `reve.*` (143), `head.*` (2) and `bank_positions` (1). There are 22 transformer layers (0–21).
- So each file is a **single REVE-base model + linear head**. It is not an ensemble or a nested state dict.
- `bank_positions` (63, 3), so it uses the 63-ch THINGS-EEG2 montage. `head.weight` (1536, 512), `head.bias` (1536,).
- `bank_positions[:3]` = `[[-0.0294, 0.0839, -0.0070], [-0.0502, 0.0531, 0.0422], [-0.0703, 0.0425, -0.0114]]`
- No tensors beyond the 146-key layout of `things_best_load.pt`, and no tensors missing from it. The key mapping is `reve.`↔`wrapped_model.model.`, `head.`↔`probe.`, `bank_positions`↔`wrapped_model.bank_positions`.

Tensor-by-tensor max|diff|:

| teammate file | vs `things_best_load.pt` | vs THINGS-H-ep10 `best.ckpt` (converted) | bit-identical tensors |
|---|---|---|---|
| adi_sub | 0.3424 (REVE), 0.1324 (head), 0 (bank) | 0.1577 (REVE), 0.1327 (head), 0 (bank) | 5/146 |
| reve_full | 0.3400 (REVE), 0.1224 (head), 0 (bank) | 0.1895 (REVE), 0.1293 (head), 0 (bank) | 5/146 |
| adi_sub vs reve_full | — | — | 5/146, max 0.2025 |
| (sanity) ep10 vs things_best_load | 0.2148 | — | 5/146 |

The 5 identical tensors are always `bank_positions` and `reve.final_layer.{1,2}.{weight,bias}`. `final_layer` is not used by the `return_output` path, so it stays at the pretrained value.

**Verdict:** both files are fine-tunes of reve-base on the same 63-ch THINGS bank. Neither is our THINGS-H (`things_best_load.pt`), our THINGS-H-ep10, or the other teammate file.

**ep10 caveat:** no exported load file exists for any ep10 run. The registry says "NOT exported yet", and a search found no `*ep10*load*`. I therefore compared against `best.ckpt` of THINGS-H-ep10 (uid …924-00e1a5e5, epoch 5, step 36000), in memory. I used the load-file conversion: strip `model.`, drop `loss.temperature`, which gives 146 keys. I chose THINGS-H-ep10 rather than SHO-5 (also ep10) because SHO-5 is a 32-ch Xu2025 model whose bank cannot match a 63-ch file.

### Which preprocessing matches such weights

- `reve.yaml` (installed `neuralbench/models/reve.yaml`) preprocesses in the **data extractor**: 200 Hz, band-pass 0.5–99.5, StandardScaler, clamp 15. It has no in-model normalisation.
  - The attached ReveClip Solver only resamples to 200 (linear interpolate) and then calls REVE.
  - **This is consistent with REVE trained via `reve.yaml`.**
- `reve_harness.yaml` has no `data.neuro` override, so it gets the harness 120 Hz input. The `_HarnessReveWrapper` (model_factory.py) does "resample to 200 → per-window per-channel z-score → clamp".
  - That is what submission_v3 does, and the EXPORT-1/3/4 rows show max|NB − Solver| = 0.0 for it.
  - **Weights trained with reve_harness need the v3-style Solver; ReveClip would feed them un-z-scored input.**
- From the registry:
  - B04 says only "REVE on THINGS-EEG2 for warm-up", with bank (63;3) and head (1536;512). It does not name a config.
  - EXPORT-1 notes the old warm-up Solver (`submission_reve_things_v0.py`) as a separate, resample-only lineage.
  - So the Solver suggests reve.yaml-style training. **This is inferred from the Solver, not verified.** The weights themselves carry no preprocessing information, and there is no teammate training config or log here.
- Two further points, inferred from the code and not executed:
  - **Input mismatch:** even if the weights were trained with reve.yaml, ReveClip at inference receives the harness input (120 Hz, 0.1–75 Hz, RobustScaler, ±20 clamp), not StandardScaler'd 200 Hz data.
  - **Will not load on 32-ch data:** ReveClip builds `bank_positions` as `(meta["n_chans"], 3)` and loads strictly, so with 32-ch input a 63-ch file fails at load with a size mismatch. It also does not reorder channels by name.

## B. L2-normalising before the subject-level average (SHO-H, full test, 64,754 segments)

Method:
- `norm_eval.py` imports `open_run`, `read_array`, `l2n`, `KEEP` and `PREFIX` from `tools/ensemble_eval.py`.
- It builds the metrics the same way and scores with NeuralBench `TestFullRetrievalMetrics._get_test_full_metrics`, for both subject-agg (`retrieval_set_size=None`) and single@250.
- Variant (3) needs a step inside that function, so it replicates the function's subject-agg branch (`agg_per_group` on y_true, `agg_retrieval_preds`, then `metric.update`) and adds the renormalisation.
- That manual path reproduces the function bit-for-bit on raw and on l2n (asserted).

**Controls (exact float equality with `results/ens2/shoH_3seeds_full.csv`):**
```
SHO-H-s33 CONTROL raw: subj-agg 0.19875000417232513 vs logged 0.19875000417232513; single@250 0.07045124471187592 vs logged 0.07045124471187592 -> EXACT MATCH
SHO-H-s34 CONTROL raw: subj-agg 0.18000000715255737 vs logged 0.18000000715255737; single@250 0.06923124194145203 vs logged 0.06923124194145203 -> EXACT MATCH
SHO-H-s36 CONTROL raw: subj-agg 0.1875 vs logged 0.1875; single@250 0.07062111794948578 vs logged 0.07062111794948578 -> EXACT MATCH
```

| run | variant | subj-agg top5 | subj-agg top1 | single top5@250 | single top1@250 |
|---|---|---|---|---|---|
| s33 | raw | **0.1988** | 0.0575 | 0.0705 | 0.0169 |
| s33 | l2n | 0.1937 | 0.0512 | 0.0705 | 0.0169 |
| s33 | l2n+renorm | 0.1937 | 0.0512 | 0.0705 | 0.0169 |
| s34 | raw | **0.1800** | 0.0400 | 0.0692 | 0.0169 |
| s34 | l2n | 0.1750 | 0.0400 | 0.0692 | 0.0169 |
| s34 | l2n+renorm | 0.1750 | 0.0400 | 0.0692 | 0.0169 |
| s36 | raw | **0.1875** | 0.0675 | 0.0706 | 0.0169 |
| s36 | l2n | 0.1787 | 0.0625 | 0.0706 | 0.0169 |
| s36 | l2n+renorm | 0.1787 | 0.0625 | 0.0706 | 0.0169 |

Embedding norms (per trial, population std):

| run | ‖e‖ mean | ‖e‖ std | CV | per-subject mean (sid 3 / 6 / 9 / 19) | ‖subject×image raw mean‖ mean ± std |
|---|---|---|---|---|---|
| s33 | 40.75 | 14.69 | 0.360 | 51.0 / 39.1 / 43.2 / 29.5 | 21.95 ± 6.97 |
| s34 | 38.63 | 13.93 | 0.361 | 48.3 / 37.7 / 41.1 / 27.2 | 21.51 ± 7.17 |
| s36 | 41.44 | 15.15 | 0.366 | 51.6 / 40.1 / 44.5 / 29.5 | 22.40 ± 7.17 |

Subject IDs 3, 6, 9 and 19 map to subjects 12, 15, 18 and 9 (from the ens2 log crosstab).

**Reading:**
- **Pre-normalising lowers full-test subject-agg in all 3 seeds:**
  - s33: −0.0050
  - s34: −0.0050
  - s36: −0.0088
  - Mean −0.0063, which is 4, 4 and 7 of 800 subject×image items.
  - The effect is small and comes from n = 3 seeds of one model family, so it is not a reason to change anything. It is certainly not a gain.
- **Single-trial is unchanged,** as it must be: the scores depend only on direction.
- **(3) equals (2) exactly.** This is expected from the code: `Rank._compute_sim` uses `norm_kind="y"`, which normalises only the candidates. A positive rescale of a query row cannot change that row's ranking.
- **What raw averaging does:** it weights each trial by its norm (CV ≈ 0.36). The scores suggest higher-norm trials are slightly more informative. This is a hypothesis only; I did not test it.

Peak RSS (`/usr/bin/time -v`, one run per invocation):
- s33: 3.11 GB (1:12)
- s34: 3.10 GB (0:53)
- s36: 3.11 GB (0:42)
- Part A: 1.26 GB

All are under the 6 GB limit.

## Not verified
- **Which file you meant:** I don't know which of the two teammate files "the teammate's weights.pt" refers to, so both are reported.
- **How the weights were trained:** there is no config, log or checkpoint history for either file. The reve.yaml-vs-harness conclusion rests on the Solver code only.
- **B04's 0.30 warm-up score:** it was reported by Adi and is still not verified by us.
- **ep10 comparison:** it was made against `best.ckpt` (converted in memory), not an exported load file, because none exists.
- **ReveClip on 32-ch data:** the failure and channel-order points are read from the code; I did not execute them.
- **Significance:** no test of the B deltas (no bootstrap). They are at the level of a few items out of 800.
