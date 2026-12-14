## SHO-H protocol (subject-held-out)

These results are not comparable to the sealed-A 0.3563 table. SHO-H trains without the 4 test subjects.

Metric: px_eval, window mode, 800 (subject, image) queries, 200-way SHARP gallery, paired 95% bootstrap with 2,000 resamples.

### AUX-CONCEPT (concept-classification auxiliary head, λ = 0.1)

| Seed | Candidate uid / matched baseline uid | top-1 | top-5 |
|---|---|---|---|
| s34 | …973-2be0ffff / …1043-92d453f4 | 0.0400 → 0.0413 (+0.0013, CI [−0.0100, +0.0125]) | 0.1750 → 0.1775 (+0.0025, CI [−0.0150, +0.0200]) |
| s36 | …973-3778e296 / …950-9273d9ee | 0.0625 → 0.0488 (−0.0138, CI [−0.0275, −0.0012]) | 0.1787 → 0.1775 (−0.0013, CI [−0.0187, +0.0175]) |

Verdict: no top-5 gain at either seed. Top-1 is slightly worse at s36.

## Sealed-A protocol: TEXT-1 (replaces the "pending" entry)

TEXT-1 (CLIP-text auxiliary head, λ = 0.1), seed 33, uid …994-f242f1e1, vs sealed-A s33:

| Metric | Baseline | TEXT-1 | Diff [95% CI] |
|---|---|---|---|
| top-5 | 0.3563 | 0.3563 | +0.0000 [−0.0175, +0.0187] |
| top-1 | 0.1412 | 0.1525 | +0.0112 [−0.0037, +0.0262] |

Verdict: no gain; it fails the pass bar (top-5 CI lower bound > 0).
