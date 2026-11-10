# WEEK1 summary (Xu2025 subject-held-out, full test)

Written 2026-10-17T09:02:36 by the SUMMARY job. Metric: full-test `top5_acc_subject-agg` from saved predictions (tools/ensemble_eval.py, one run per call). Rule: PROMISING if 2-seed mean >= 0.209 and each seed > 0.190; DROP if mean < 0.195; else AMBIGUOUS. INCOMPLETE = a seed is not `ok` (rule not applied). Two seeds only: this is a screen, not a result.

## Baseline: SHO-H (reve_harness)

| run | s33 | s34 | s36 | mean (3) | sd | mean (s33,s34) |
|---|---|---|---|---|---|---|
| SHO-H registry | 0.1988 | 0.1800 | 0.1875 | 0.1888 | 0.0095 | 0.1894 |

Control re-score at the start of the chain: s33 0.1988 (ok) / s34 0.1800 (ok). Reproduced; scorer is trusted.

## Variants

| variant | change | s33 | s34 | 2-seed mean | Δ vs SHO-H s33/s34 mean | verdict |
|---|---|---|---|---|---|---|
| wd03 | weight_decay 0.05 -> 0.3 | 0.1750 | 0.2025 | 0.1887 | -0.0007 | **DROP** |
| bs128 | batch size 64 -> 128 (2x samples, same 6000-step cap) | 0.1725 | 0.1725 | 0.1725 | -0.0169 | **DROP** |
| bs256 | batch size 64 -> 256 (cap not binding: 3310 steps/epoch, 2.2x samples, 0.55x steps) | 0.1750 | 0.1600 | 0.1675 | -0.0219 | **DROP** |
| SHO-H | (baseline) | 0.1988 | 0.1800 | 0.1894 | 0 | — |

## Single-trial (top5@250, full test)

| variant | s33 | s34 |
|---|---|---|
| SHO-H | 0.0705 | 0.0692 |
| wd03 | 0.0705 | 0.0722 |
| bs128 | 0.0666 | 0.0662 |
| bs256 | 0.0682 | 0.0678 |

## Every job

| job | role | variant | seed | sacct state | elapsed | GPU | post-run check | refusals | OOM | score status | intended key in uid config |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 28117 | control | SHO-H | 33 | <no sacct> |  |  |  |  |  | ok |  |
| 28118 | control | SHO-H | 34 | <no sacct> |  |  |  |  |  | ok |  |
| 28119 | train | wd03 | 33 | <no sacct> |  | A100-SXM4-40GB MIG 3g.20gb | 0 |  | no | ok | lightning_optimizer_config.optimizer.kwargs.weight_decay=0.3 (OK) |
| 28120 | score | wd03 | 33 | <no sacct> |  |  |  |  |  |  |  |
| 28121 | train | wd03 | 34 | <no sacct> |  | A100-SXM4-40GB MIG 3g.20gb | 0 |  | no | ok | lightning_optimizer_config.optimizer.kwargs.weight_decay=0.3 (OK) |
| 28122 | score | wd03 | 34 | <no sacct> |  |  |  |  |  |  |  |
| 28123 | train | bs128 | 33 | <no sacct> |  | A100-SXM4-40GB MIG 3g.20gb | 0 |  | no | ok | data.batch_size=128 (OK) |
| 28124 | score | bs128 | 33 | <no sacct> |  |  |  |  |  |  |  |
| 28125 | train | bs128 | 34 | <no sacct> |  | A100-SXM4-40GB MIG 3g.20gb | 0 |  | no | ok | data.batch_size=128 (OK) |
| 28126 | score | bs128 | 34 | <no sacct> |  |  |  |  |  |  |  |
| 28127 | train | bs256 | 33 | <no sacct> |  | A100-SXM4-40GB MIG 3g.20gb | 0 |  | no | ok | data.batch_size=256 (OK) |
| 28128 | score | bs256 | 33 | <no sacct> |  |  |  |  |  |  |  |
| 28129 | train | bs256 | 34 | <no sacct> |  | A100-SXM4-40GB MIG 3g.20gb | 0 |  | no | ok | data.batch_size=256 (OK) |
| 28130 | score | bs256 | 34 | <no sacct> |  |  |  |  |  |  |  |
| 28131 | summary | - | - | <no sacct> |  |  |  |  |  |  |  |

Post-run config check must be `0` for every training job. All training jobs that logged it report 0.

Logs: `logs/nb_<job>.log` (training), `logs/nbcpu_<job>.log` (scoring/summary), `results/week1/csv/<variant>-s<seed>.{csv,log}` (ensemble_eval output). Raw rows: `results/week1/scores.csv`.

## Machine-readable gate lines

```
GATE wd03 DROP
GATE bs128 DROP
GATE bs256 DROP
BEST none
```
