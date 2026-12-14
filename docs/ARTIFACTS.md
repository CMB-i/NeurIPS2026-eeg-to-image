# Artifacts that are not in git

Weights, checkpoints and submission zips are excluded from the repository (`.gitignore`: `*.pt`, `*.ckpt`, `*.zip`, `*.npy`). They live in a **private backup outside the repo**, not on GitHub. This table lists what exists and how to verify a copy.

"Repo evidence" says where the repo itself records the value. Rows marked *maintainer-supplied* have no record in the repo's files and were entered from the maintainer's notes.

| Artifact | Size | Hash | Repo evidence |
|---|---|---|---|
| `best.ckpt` of sealedA s33 (job 25919, uid `923-d69579ce`), the audited checkpoint | not recorded | sha256 `47fd1c69e1c1be24eca7e0435585422920fc3a071405eeaa7e82437baee70114` | `docs/METHODS.md`, `docs/SEALED_RETRAIN.md`, `docs/SEALED_A_FINAL_REPRODUCTION_REPORT.md` |
| `sealedA_s33_v3_submission.zip` (single model, scored 0.000876) | not recorded | sha256 `2bf85b37d40d6fbbdcc6b424c546fe603be7bccf7a078354c1fb41611ab9cec7` | `docs/SEALED_A_FINAL_REPRODUCTION_REPORT.md:13`, `docs/SEALED_RETRAIN.md:5` |
| `ens2` submission zip (sealedA s33 + s34, raw mean) | 520,156,114 B | sha256 `cd1a00d3a82c5c6cf560edd545929d5f2d5a66e20a40d13128d4a513472f3366` | *maintainer-supplied* |
| `sealedA_s33_load.pt` | 280,220,756 B | md5 `5a7986cbb26efcb5c396921e6d71099f` | md5 and size *maintainer-supplied*. `docs/SEALED_RETRAIN.md:188` records a (truncated) sha256 `d3d15d6e…568c` for this file |
| `sealedA_s34_load.pt` | 280,220,756 B | md5 `3594f8feec58f06ec7c6d8ef2f884171` | *maintainer-supplied* |
| `best.ckpt` of sealedA s34 | not recorded | sha256 `adef4172db75e77c53bb43545b1ec6bab50ae78b1b456c2c497b2d52636db2ce` | `docs/METHODS.md` (carried over from the earlier version) |
| sealedA s34 single-model zip | not recorded | sha256 `570bdc054709a5766106c28c7e902dad5daf126cd7251186e00e2b05365770a6` | `docs/METHODS.md` (carried over) |

The `ens2` solver source is in the repo: `submission/submission_ens2.py`, sha256 `d9dfc75f41d0ddfe12a9d655901c953b00b78ebba858b0f2ef8d54640ddcd1a4`.

## Verifying a copy

```bash
sha256sum best.ckpt
md5sum sealedA_s33_load.pt sealedA_s34_load.pt
sha256sum ens2_submission.zip sealedA_s33_v3_submission.zip
```

On macOS use `shasum -a 256` and `md5`. A reproduction on other hardware is expected to give predictions within the audit band but not necessarily bit-identical weights (`docs/METHODS.md`).
