# WEEK1: unattended one-change screens on the Xu2025 subject-held-out split

Queued 2026-10-16 16:19 IST as one linear `afterany` chain of 15 jobs. Nothing was submitted to Codabench and nothing was committed.

## What runs

Each variant is `reve_harness` plus exactly one change. Each is trained for seeds 33 and 34 with `NB_SAVE_PREDS=1`, then scored on the **full** test set from its saved predictions (`tools/ensemble_eval.py`, one run per job).

| order | job | role | variant | seed | depends on |
|---|---|---|---|---|---|
| 1 | 28117 | score (control) | SHO-H | 33 | — |
| 2 | 28118 | score (control) | SHO-H | 34 | 28117 |
| 3 | 28119 | train (GPU) | wd03 | 33 | 28118 |
| 4 | 28120 | score | wd03 | 33 | 28119 |
| 5 | 28121 | train (GPU) | wd03 | 34 | 28120 |
| 6 | 28122 | score | wd03 | 34 | 28121 |
| 7 | 28123 | train (GPU) | bs128 | 33 | 28122 |
| 8 | 28124 | score | bs128 | 33 | 28123 |
| 9 | 28125 | train (GPU) | bs128 | 34 | 28124 |
| 10 | 28126 | score | bs128 | 34 | 28125 |
| 11 | 28127 | train (GPU) | bs256 | 33 | 28126 |
| 12 | 28128 | score | bs256 | 33 | 28127 |
| 13 | 28129 | train (GPU) | bs256 | 34 | 28128 |
| 14 | 28130 | score | bs256 | 34 | 28129 |
| 15 | 28131 | SUMMARY | — | — | 28130 |

How the jobs are launched:
- **Training:** `NB_SEED=<s> NB_SAVE_PREDS=1 sbatch --export=ALL slurm/nb.sbatch eeg image --dataset xu2025alljoined_subjho -m reve_harness_<tag> --retry`. This is the same form as SHO-H s36, the SHO-H run that saved predictions.
- **Scoring:** `slurm/week1_score.sbatch` → `results/week1/week1_score.py`, with 2 CPU / 16 GB and no GPU. The local test peaked at 4.1 GB.
- **Summary:** `slurm/week1_summary.sbatch` → `week1_summary.py`.
- **Job ids** are also in `~/week1_jobs` and `jobs.tsv`, and the predicted uid folders are in `runs.tsv`.

| tag | only change | notes |
|---|---|---|
| wd03 | `lightning_optimizer_config.optimizer.kwargs.weight_decay` 0.05 → 0.3 | |
| bs128 | `data.batch_size` 64 → 128 | 847,118 train segments, so 6,619 batches/epoch. The 6000-step cap still binds, giving **2× samples** with the same steps and schedule. |
| bs256 | `data.batch_size` 64 → 256 | 3,310 batches/epoch, so the **cap does not bind**: 2.2× samples per epoch, but 0.55× optimizer steps (OneCycle 16,550 vs 30,000 total). |
| ~~difflr~~ | dropped | `LightningOptimizer.build(self.parameters())` (`neuralbench/pl_module.py:292`, `neuraltrain/optimizers/base.py`) passes one flat parameter iterable. There are no param groups through yaml alone, and making them would need an installed-file edit. |

## What to read on return

1. **`results/week1/SUMMARY.md`**:
   - per variant: s33, s34, the 2-seed mean and the verdict (PROMISING ≥ 0.209 mean with each seed > 0.190; DROP < 0.195; else AMBIGUOUS; INCOMPLETE if a seed is not `ok`)
   - the SHO-H baseline next to them
   - a table of every job with its sacct state, GPU slice, post-run config check, refusals, OOM, and whether the uid's `config.yaml` really carries the intended value
2. **`results/week1/scores.csv`**: one row per scoring job (`status` = ok / MISSING / SCORE_FAILED / MISMATCH / CONFIG_MISMATCH).
3. **`logs/nb_<id>.log`** for training jobs. Its last line must read `post-run config check: 0 …`. `logs/nbcpu_<id>.log` covers scoring and summary jobs, and `results/week1/csv/<variant>-s<seed>.{csv,log}` holds the raw ensemble_eval output.

**If the SUMMARY job never ran,** run `python results/week1/week1_summary.py` on the login node in the neuralbench env. It only reads `scores.csv`/`jobs.tsv` and sacct.

**First check:** both control rows (SHO-H s33/s34) must say `ok` with 0.19875… and 0.18000…. If they don't, the scorer is not trustworthy.

## How failures are handled (nothing trains on a modified config)

Every link is `afterany`, so a failed, OOM-killed or cancelled job lets the chain continue. Its scoring job then writes a `MISSING` row, because the uid folder has no `test_predictions/`.

`nb.sbatch` edits `defaults/grid.yaml` (seed) and `defaults/config.yaml` (`save_test_predictions: true`) only after copying them to `<file>.job<id>`. They are restored in three ways:
- **Python error / CUDA OOM:** `set -e` → EXIT trap restores both files and prints `post-run config check: 0 …`.
- **scancel / time limit (SIGTERM):** same trap.
- **SIGKILL (host-RAM cgroup OOM):** the trap does not run. The *next* `nb.sbatch` finds `<file>.job<old id>`, sees that job is no longer running, and restores it before doing anything. That shows up as `restored … from stale backup` in the next log and as a "refusal" note in SUMMARY.

If `save_test_predictions:` or `eval_only:` were somehow left in `config.yaml` without a backup, the next GPU job refuses rather than training:
- `save_test_predictions already in …` (NB_SAVE_PREDS=1)
- `eval_only found … refusing to run`

Every later GPU job would then refuse too, the scorers would write MISSING, and SUMMARY lists the refusals. A missing post-run check line or a non-zero value is flagged in bold in SUMMARY.

## Estimated finish

Measured reve_harness bs64 jobs took 1h27 to 5h14 depending on the MIG slice. Past jobs landed on 3g.20gb 29×, 2g.10gb 7×, 4g.20gb 6× and 1g.5gb 2×. Each scoring job takes about 1 min.

| variant | per run (assumes time ∝ samples) | 2 seeds |
|---|---|---|
| wd03 | 1h27–5h14 | 2h54–10h28 |
| bs128 | ~2h54–10h28 | ~6h–21h |
| bs256 | ~3h10–11h30 | ~6h20–23h |

- **Total GPU time:** roughly **15 h (fast slices) to ~2.3 days (slow slices)**, plus queue waits for a free GPU. Expect SUMMARY between **2026-10-17 ~08:00 and ~2026-10-19**.
- **OOM ends early:** a bs128 job on a 1g.5gb slice, or bs256 on 1g.5gb or 2g.10gb, would fail with OOM within minutes. That shortens the chain.
- **Worst case:** a hung job holds the chain up to nb.sbatch's 3-day limit. Past jobs 25466 (FAILED, 15h55) and 25321 (CANCELLED, 20h11) show long-running failures happen.

## GPU memory (CPU estimate, `mem_estimate.py` / `.log`)

The estimate counts autograd-saved activation bytes for the reve_harness shape at batch sizes 4, 8 and 16, extrapolated linearly. On top of that it adds params + grads + AdamW (1.04 GiB, 70,042,626 params, matching the Lightning summary). CUDA context (~0.5 GiB) and transient peaks are **not** included.

| batch | estimate | 1g.5gb (~4.75 GiB) | 2g.10gb (9.6 GiB) | 3g/4g.20gb |
|---|---|---|---|---|
| 64 | 3.1 GiB | fits (observed: THINGS-INIT 26833/26834 completed on 1g.5gb) | fits | fits |
| 128 | 4.9 GiB | likely OOM | fits | fits |
| 256 | 8.5 GiB | **will not fit** | marginal | fits |

## Larger REVE (not queued)

- **Availability:** `brain-bzh/reve-large` is on HuggingFace (ungated), and braindecode documents it as "~400M parameters, 1250 embedding dim". Its `model.safetensors` is 1,559,929,248 B, so ≈390M fp32 parameters (5.6× reve-base). It is not downloaded.
- **Full fine-tune:** params + grads + AdamW alone come to ≈6.2 GB before activations, so it **cannot** be fine-tuned on a 1g.5gb slice. It needs a 20 GB slice, and on 2g.10gb only a small batch might fit.
- **Inference / frozen backbone:** the weights are 1.56 GB, so inference-only use or a frozen-backbone linear probe would fit in 5 GB.
- **16 GB host RAM:** loading adds ~1.6–3 GB on top of SHO-H's ~12 GB MaxRSS. That is probably tight but feasible; it is unverified.

## Checks done before queueing

- `dryrun.log`:
  - All 6 runs PASS. The uid did not exist in each case.
  - Each resolved diff vs SHO-H s33 is only the intended key plus `save_test_predictions` (plus `seed` for s34).
  - Each key exists in the SHO-H resolved config, and the instantiated value equals the target.
  - The predictor reproduced the SHO-H s33, s34 and s36 uids.
- Gate re-checked immediately before `sbatch`:
  - The grep of `defaults/config.yaml` for `eval_only|save_test_predictions` printed nothing.
  - No `defaults/*.job*` backups were present.
  - `squeue -u $USER` was empty.
- The registry was backed up to `experiments/registry.csv.bak_20261016_week1` before rows `WEEK1-<tag>-s33/s34` were added.
- New files:
  - `neuralbench/models/reve_harness_{wd03,bs128,bs256}.yaml`, identical to the `patches/` copies (sha256 c56c6254…, 0abca109…, b9ebcee7…)
  - `slurm/week1_{score,summary}.sbatch`
  - `results/week1/*`

  No existing installed file was changed.

---

# Extension (queued 2026-10-16 ~16:45 IST): keep the GPU busy only if something is PROMISING

Nine more jobs are chained `afterany` after the week1 SUMMARY job 28131. They are listed in `results/week1/jobs_ext.tsv` and appended to `~/week1_jobs`.

| order | job | role | what it does |
|---|---|---|---|
| 16 | 28132 | gated train | wd03 s35, if `GATE wd03 PROMISING` |
| 17 | 28133 | gated train | wd03 s36, same gate |
| 18 | 28134 | gated train | bs128 s35, if `GATE bs128 PROMISING` |
| 19 | 28135 | gated train | bs128 s36, same gate |
| 20 | 28136 | gated train | bs256 s35, if `GATE bs256 PROMISING` |
| 21 | 28137 | gated train | bs256 s36, same gate |
| 22 | 28138 | gated score (CPU) | scores each of 28132–28137 whose gate is open; appends rows to `scores.csv` |
| 23 | 28139 | EXT summary (CPU) | always runs; writes `results/week1/SUMMARY_EXT.md` |
| 24 | 28140 | gated sealed | trains `reve_harness_sealed_<BEST>` (NB_SEED 33, no `--dataset`), if `BEST` is not `none` |

## The gates (`slurm/week1_gate_lib.sh`, shared by 28132–28138 and 28140)

### SUMMARY.md lines
SUMMARY.md now ends with machine-readable lines:
- `GATE <tag> PROMISING|DROP|AMBIGUOUS|INCOMPLETE`, one per variant
- `BEST <tag>|none`: the PROMISING variant with the highest 2-seed mean

Job 28131's batch script was stored by Slurm at submit time. What it reads at run time is `results/week1/week1_summary.py`, which was edited additively to emit these lines; the backup is `week1_summary.py.bak_preGATE`. The verdict now compares at 1e-6, because float32 stores 0.195 as 0.19499999…, so an exact 0.195 mean is AMBIGUOUS, not DROP.

### Trust check (all gated jobs)
A gate is open only if `SUMMARY.md` exists and is **newer than `logs/nbcpu_28130.log`**, the log of the last week1 scoring job. If 28130 never ran, the gate stays closed.

The spec said `logs/nb_28130.log`, but 28130 is a CPU job named `nbcpu`, so that file can never exist.

### Training gates (28132–28137)
- **Opens on:** exactly one line `GATE <tag> PROMISING`.
- **Also refuses** if the `-m` argument is not `reve_harness_<tag>`, or if NB_SEED or NB_SAVE_PREDS=1 is missing.
- **When open:** it `exec`s `slurm/nb.sbatch` unchanged.

### Scoring (28138)
Same gate per tag.

### Sealed gate (28140)
- **Opens on:** exactly one `BEST <tag>` line, with `<tag>` in wd03|bs128|bs256 and its GATE line PROMISING.
- **Also requires:** `models/reve_harness_sealed_<tag>.yaml` exists and is byte-identical to `patches/`.
- **When open:** it sets NB_SEED=33, unsets NB_SAVE_PREDS and NB_EVAL_ONLY, and runs `slurm/nb.sbatch eeg image -m reve_harness_sealed_<tag> --retry`.
- **Note:** it does **not** wait for the 4-seed confirmation, as instructed.

### Closed gates
A closed gate prints `[week1-gate] … DECISION: …` and exits 0, so sacct shows COMPLETED in seconds. It requests a GPU slot while doing nothing, so expect a short queue wait per closed job.

## Read on return (in this order)
1. **`SUMMARY.md`:** the week1 verdicts, plus the `GATE` / `BEST` lines at the bottom.
2. **`SUMMARY_EXT.md`:**
   - whether the gates were trusted
   - per PROMISING variant: s33–s36, the 4-seed mean, sd, Δ vs the SHO-H 3-seed mean 0.1888, and the paired Δ on s33/s34/s36
   - what the sealed job decided
   - SHO-H s35 has no full-test score (no saved predictions), so the reference is the 3-seed mean
3. **`scores.csv`:** all rows, including s35/s36.
4. **`logs/nb_<id>.log` for 28132–28137 and 28140:** the first lines are the gate decision. A job that trained ends with `post-run config check: 0 …`.
5. **`logs/nbcpu_28138.log` / `_28139.log`.**

## Timing if gates open
- **Per PROMISING variant:** 2 more GPU runs, at the same per-run times as above (wd03 1h27–5h14; bs128 ~2h54–10h28; bs256 ~3h10–11h30 per run).
- **Sealed retrain:** SEALED-A took 1h26–1h45 (jobs 25919/25920/26077, measured); slower MIG slices could take up to ~3–4× that. bs128 is ~2× and bs256 ~1.6× the samples (estimated).
- **Worst case (all three PROMISING):** ~6 extra runs + 1 sealed, i.e. 1.5–3 more days after SUMMARY. That still lands before ~Oct 23 if no job hangs.

## Memory (sealed)
- **Host RAM:** SEALED-A peaked at 13.9–14.3 GB of 16. A larger batch only adds the in-flight loader batches (2 workers × prefetch 2 × B × (32×120 + 1536) floats): ~11 MB at 128 and ~22 MB at 256. That is negligible, by calculation; it was not measured.
- **GPU:** same as the week1 estimate (same 32-ch model): ~4.9 GiB at 128 and ~8.5 GiB at 256, plus CUDA context. That means OOM on 1g.5gb at both sizes, and bs256 is marginal on 2g.10gb.

## Evidence
- `dryrun_ext.log`:
  - 6 new s35/s36 uids, each diff vs reve_harness = the variant key only.
  - 3 sealed uids are new, and each diff vs SEALED-A-s33 as run = the variant key only (+ `data.target.device` cuda/cpu, not in the uid). The method reproduces SEALED-A itself (uid.yaml diff empty).
- `ext_tests/summary_gate_lines.log`: GATE/BEST lines on 5 fake scenarios, including boundaries.
- `ext_tests/gate_tests.log`, `gate_tests_sealed_v2.log`: every gate path with a fake nb.sbatch.
- `ext_tests/SUMMARY_EXT.fake_one_promising.md`.
