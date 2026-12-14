# Post-deadline ideas (untested)

None of the ideas below has been run. They are listed so that someone can test them under one fixed protocol. Idea-specific scoping for dynamic UBP and multimodal targets is in `experiments/dgx_nov21_22/post_deadline/plan_dynamic_ubp_and_multimodal.md`.

## Untested ideas

- SAMGA / RPA-style methods.
- Dynamic per-sample UBP (uncertainty-based progressive blur). The static k51 variant failed (`docs/NEGATIVE_RESULTS.md`); the scoping note proposes a sharp-anchored variant, since the hidden gallery is sharp.
- Per-modality encoders.
- EMA of weights.
- Differential learning rate (backbone vs head).
- A shared head initialisation for weight soups.
- REVE-large. It needs more host RAM than the 16 GB account quota (the earlier attempt was killed by a host-RAM OOM at 16 GiB, which is not evidence about accuracy: `results/large1/VERDICT.md`; recipe `patches/reve_harness_large.yaml`).
- HAL-style hub-weighted loss, as a training-time answer to the hubness seen in the post-hoc analysis.

## Protocol for any new idea

1. **Recipe:** `reve_harness_sealed_a` with the idea added, **seed 33**, all 20 subjects, nothing else changed.
2. **Scoring:** `px_eval` (`experiments/dgx_nov21_22/lg_eval/local_eval_export/px_eval.py`), window mode, 200-way **sharp** gallery, 800 queries.
3. **Comparison:** paired 95% bootstrap (2,000 resamples) against the matched baseline, sealedA s33: **top-5 0.3563, top-1 0.1412**.
4. **Pass bar:** the CI lower bound of the top-5 difference must be above 0. The seed-to-seed control (s33 + s34 blend) moved top-5 by +0.0050 with CI [−0.0125, +0.0225], so a single-seed gain below about 0.02 cannot be told from noise.
5. **Replicate:** repeat with a second seed (34) and compare against that seed's baseline, **top-5 0.3538** (`experiments/dgx_nov21_22/smooth_test/out_42304.log`).
6. **Do not mix protocols.** Subject-held-out (SHO-H) numbers are about 0.175 top-5 and are not comparable.
7. **Deployability:** the scorer is stateless and sees shuffled windows, so any method that needs the whole query set (e.g. CSLS) is out.
