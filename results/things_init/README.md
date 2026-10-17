# THINGS-INIT: what to read on Monday

**Question:** Does harness-matched THINGS-H init beat plain SHO-H on held-out Xu2025 subjects?

The SHO-H recipe is `-m reve_harness`, `--dataset xu2025alljoined_subjho`, lr 1e-4, 5 epochs, 6000 batches per epoch. These runs change one thing: they start from
`~/adi_sub/things_best_load.pt`, the THINGS-H best.ckpt (uid …923-43bc9f2c, epoch 3). The run keeps its own 32-channel
Xu2025 `bank_positions`, and the 63-channel bank is skipped. 26833's log shows
`Size mismatch for wrapped_model.bank_positions … [63, 3] … [32, 3]. Keeping …`.

## Read in this order

1. **`VERDICT.txt`**: the first line is one of these:
   - `KEEP`: the mean of s33 and s34 is ≥ 0.205, and each seed is ≥ 0.195.
   - `DROP`: the mean of s33 and s34 is < 0.195.
   - `AMBIGUOUS`: anything else. The 4-seed mean and sd are reported, with no recommendation.
   - `CONTROL FAILED`: SHO-H s33/s34/s36 did not reproduce 0.1988/0.1800/0.1875, so do not trust any number.
   - `INCOMPLETE`: s33 or s34 has no usable full-test score.

   Below the first line are the per-seed full-test subject-agg scores, the 4-seed mean (sample sd), each job's log health and the installed-config state.
   Runs without predictions are listed as `MISSING`.
2. **`scores.csv`**: one row per run (3 control + 4 THINGS-INIT), with full and every8 subject-agg, single-trial@250 and status.
3. **`eval_<run>.log`**: one `tools/ensemble_eval.py` invocation per run, with `/usr/bin/time -v` peak memory (about 4.4 GB).
4. **Logs**, in the repo `logs/` folder, listed below in chain order. Every link is `afterany`.

| # | job | what | log |
|---|---|---|---|
| 1 | 26833 | THINGS-INIT s33 (done Fri 16:59; full-test pre-check 0.1975) | `logs/nb_26833.log` |
| 2 | 26834 | THINGS-INIT s34 (started Fri 17:00) | `logs/nb_26834.log` |
| 3 | 26839 | THINGS-INIT s35 | `logs/nb_26839.log` |
| 4 | 26840 | THINGS-INIT s36 | `logs/nb_26840.log` |
| 5 | 26841 | CPU scoring and verdict, writes this folder | `logs/nbcpu_26841.log` |
| 6 | 26934 | SEALED-THINGS s33: **trains only if VERDICT = KEEP** | `logs/nb_26934.log` |
| 7 | 26935 | SEALED-THINGS s34: **trains only if VERDICT = KEEP** | `logs/nb_26935.log` |

**GPU logs 1–4** should end with `[nb.sbatch] post-run config check: 0 …`.

**Logs 6–7** start with `[sealed-gate] … verdict: …`:
- If the verdict was not KEEP, they say `not training` and that is all they do.
- If it was KEEP, they continue as a normal nb.sbatch run: `-m reve_harness_sealed_a`, no `--dataset`, seeds 33 and 34, no NB_SAVE_PREDS.
- Compare those runs only with SEALED-A s33/s34 (0.2637 / 0.2713, subject-seen test).
- Using them in a submission means declaring THINGS-EEG2 pretraining.

## If something is missing

- **No `VERDICT.txt`:** read `logs/nbcpu_26841.log`, then rerun on the login node (about 3 min, about 4.4 GB per run):
  `python tools/things_init_verdict.py --out results/things_init --job s33=26833 --job s34=26834 --job s35=26839 --job s36=26840`
  The sealed jobs will then have skipped themselves; resubmit them by hand if the verdict is KEEP.
- **A GPU log stops with `refusing to run` or `already in`:** an earlier job left an edit in the installed `defaults/config.yaml` without a backup.
  nb.sbatch refused to train on that config, and the later jobs in the chain refuse the same way.
- Uids, predicted by dry-run, are under `~/neuralbench_storage/save/neuralbench.main.Experiment.run,1/`:
  - THINGS-INIT s33 `…1026-a33d0d19`, s34 `…1026-58d69c7e`, s35 `…1026-57ff746c`, s36 `…1026-59e71383`.
  - SEALED-THINGS s33 `…999-69ca9de1`, s34 `…999-5ec2e555`.
