# WEEK1-EXT summary

Written 2026-10-16T16:39:28. SUMMARY.md is fresh (newer than /tmp/claude-1316/-dgxa-home-se24ucse119/f7c9f56d-ae5e-462b-a503-fdab3c03c468/scratchpad/gatetest/gate_after.log).

Gate lines read from SUMMARY.md: `GATE wd03 PROMISING`, `GATE bs128 AMBIGUOUS`, `GATE bs256 DROP`, `BEST wd03`.

SHO-H reference (full test, saved predictions): s33 0.1988, s34 0.1800, s36 0.1875 → mean 0.1888, sd 0.0094. SHO-H s35 has no full-test score, so this is a 3-seed mean, not 4.

## Promising variants, 4 seeds

| variant | s33 | s34 | s35 | s36 | n ok | mean | sd | Δ vs SHO-H 3-seed mean | paired Δ on s33/s34/s36 |
|---|---|---|---|---|---|---|---|---|---|
| wd03 | 0.2113 | 0.2087 | 0.2025 | MISSING | 3 | 0.2075 | 0.0045 | +0.0188 | +0.0206 (n=2) |

No new verdict rule is applied to 4 seeds. Read the mean against the SHO-H seed sd (~0.0095) and the paired Δ (same seeds, so the shared seed effects cancel).

## Sealed candidate (job after this one)

`BEST wd03` → the gated sealed job trains `reve_harness_sealed_wd03` (NB_SEED 33, no --dataset), unless its yaml is missing or differs from patches/.

## Extension jobs

| job | role | variant | seed | sacct state | elapsed | score status |
|---|---|---|---|---|---|---|
| 1 | gated-train | wd03 | 35 | CANCELLED by 0 | 00:00:00 | ok |
| 2 | gated-train | wd03 | 36 | CANCELLED by 0 | 00:00:00 | MISSING |

A gated job that did not train exits 0 quickly (sacct COMPLETED); its log `logs/nb_<id>.log` starts with `[week1-gate] … DECISION: …`. Training jobs end with `post-run config check: 0`.
