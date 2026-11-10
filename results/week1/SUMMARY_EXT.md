# WEEK1-EXT summary

Written 2026-10-17T09:02:38. SUMMARY.md is fresh (newer than logs/nbcpu_28130.log).

Gate lines read from SUMMARY.md: `GATE wd03 DROP`, `GATE bs128 DROP`, `GATE bs256 DROP`, `BEST none`.

SHO-H reference (full test, saved predictions): s33 0.1988, s34 0.1800, s36 0.1875 → mean 0.1888, sd 0.0094. SHO-H s35 has no full-test score, so this is a 3-seed mean, not 4.

## Promising variants, 4 seeds

| variant | s33 | s34 | s35 | s36 | n ok | mean | sd | Δ vs SHO-H 3-seed mean | paired Δ on s33/s34/s36 |
|---|---|---|---|---|---|---|---|---|---|
| (none) | | | | | | | | | |

No new verdict rule is applied to 4 seeds. Read the mean against the SHO-H seed sd (~0.0095) and the paired Δ (same seeds, so the shared seed effects cancel).

## Sealed candidate (job after this one)

No trusted BEST variant → the gated sealed job does not train.

## Extension jobs

| job | role | variant | seed | sacct state | elapsed | score status |
|---|---|---|---|---|---|---|
| 28132 | gated-train | wd03 | 35 | <no sacct> |  |  |
| 28133 | gated-train | wd03 | 36 | <no sacct> |  |  |
| 28134 | gated-train | bs128 | 35 | <no sacct> |  |  |
| 28135 | gated-train | bs128 | 36 | <no sacct> |  |  |
| 28136 | gated-train | bs256 | 35 | <no sacct> |  |  |
| 28137 | gated-train | bs256 | 36 | <no sacct> |  |  |
| 28138 | gated-score | - | - | <no sacct> |  |  |
| 28139 | ext-summary | - | - | <no sacct> |  |  |
| 28140 | gated-sealed | BEST | 33 | <no sacct> |  |  |

A gated job that did not train exits 0 quickly (sacct COMPLETED); its log `logs/nb_<id>.log` starts with `[week1-gate] … DECISION: …`. Training jobs end with `post-run config check: 0`.
