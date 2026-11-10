# Warm-up ensemble zips (THINGS-EEG2, 63 ch)

Built 2026-10-16, CPU only. **Not uploaded.** Each zip is `zip -j`: files at the root and one Python file. The zips are in `~/warmup_zips/`.

| zip | bytes | sha256 | members | est. board duration |
|---|---|---|---|---|
| `zA_things_h_ep10.zip` | 520,308,707 | `c015452acae6b79d70ab2a10698e29a214b74ab91f38f4f95e7ac32369586464` | M1 + M2 (harness) | ≤ ~954 s |
| `zB_teammate_reve_full.zip` | 260,075,804 | `a82ed07200c6e98fefee5938d8ff2a7862a602c41be0c02b3606b35590e2b6d8` | M3 (plain) | ~477 s |
| `zC_all4.zip` | 1,040,425,726 | `beed407ebf0d83ece841abb85f39f8a221a1c47f426210fce31cd9462c76c92d` | M1 + M2 + M3 + M4 | ≤ ~1,908 s ⚠ |

The three zips total 1.82 GB, well under the 15 GB shared Codabench storage.

## Members

| | weights file in zip | source | mode |
|---|---|---|---|
| M1 | `m1_things_h.pt` | `~/submission_things/weights.pt`: the EXPORT-2 export of `~/adi_sub/things_best_load.pt` (THINGS-H, epoch 3). It is bit-identical to the load file. This is the model that scored 0.38. | harness |
| M2 | `m2_things_ep10.pt` | THINGS-H-ep10 `best.ckpt` (uid …924-00e1a5e5, epoch 5, sha256 `3dabe167…b336`). Converted to `~/adi_sub/things_ep10_load.pt` exactly as in SEALED_RETRAIN.md §7 step 1: 146 keys, same layout and 63-ch bank as M1, sha256 `6bdf6868…7798`. Then exported with `tools/export_submission.py --channels things63`, which verifies the channel order against the bank. | harness |
| M3 | `m3_teammate_reve_full.pt` | `~/teammate_sub/reve_full/weights.pt` (sha256 `4b506159…1d1f`) | plain |
| M4 | `m4_adi_b04.pt` | `~/adi_sub/weights.pt` (B04, sha256 `b9cea7d5…2796`) | plain |

Local NeuralBench scores for the harness members on the THINGS public test (single-trial top5@250, the warm-up metric):
- M1: 0.3858
- M2: 0.3864

M3 has no local score. M4 was reported by Adi as 0.30 on the board; we have not verified that.

## Solver (one generated `submission.py` per zip)

`results/warmup_zips/build_solver.py` writes the Solver. It copies the reused code **verbatim**, and asserts that each copied segment occurs byte-for-byte in the source file, whose sha256 is checked:
- **harness:** `_normalise_name`, `_match_channels`, `HarnessReve` from `submission/submission.py` (sha256 `c649d505…f59a`, the things_submission.zip Solver). It selects channels by name, interpolates to 200 samples, z-scores per window and clamps at 15.
- **plain:** `REVE_SFREQ`, `REVE_N_TIMES`, `EMBED_DIM`, `ReveClip` from `~/teammate_sub/reve_full/submission.py` (sha256 `28a0332f…f82b`, identical to `~/adi_sub/submission.py`). It does a linear resample to 200 Hz only.
  - **Channel order:** a small wrapper (`PlainByName`) selects channels by name in the THINGS_63 order using the harness `_match_channels`, then calls `ReveClip` unchanged.
  - **How the order was determined:** the `bank_positions` of M3 and M4 equal `RevePositionBank()(THINGS_63)` exactly (max|diff| 0.0). All 63 bank rows are distinct (min distance 2.9 cm), so this is the only channel order consistent with their training bank.
- **ensemble:** `torch.stack(member outputs).mean(0)`, the plain mean of raw (un-normalised) embeddings, shape (B, 1536).

## Checks (CPU)

Fake meta: the real 63 THINGS names, sfreq 120, n_times 120, input `randn*3` clipped to ±20. Logs: `check_<zip>.log`.

| check | zA | zB | zC |
|---|---|---|---|
| shape B=64/3/1 = (B,1536), all finite | ✓ | ✓ | ✓ |
| ensemble − mean(members) | 0.0 | 0.0 | 0.0 |
| each member vs its ORIGINAL Solver | 0.0, 0.0 | 0.0 | 0.0 ×4 |
| B=1 vs row 0 of B=64 (abs) | 1.3e-5 | 7.6e-6 | 6.7e-6 |
| shuffled order + `EEG X-REF` names | 0.0 | 0.0 | 0.0 |
| missing channel | ValueError | ValueError | ValueError |
| plain `load_state_dict(strict=True)` | — | passes (0 missing / 0 unexpected) | passes |
| peak RSS | 2.7 GB | 2.5 GB | 4.2 GB |

Notes on the checks:
- **B=1 vs B=64:** the difference is float32 batch-size non-determinism in matrix multiplies. Relative to embedding norms of 84–147 it is ~1e-7; it is not a logic difference.
- **zC after unzipping:** zC was also unzipped into a scratch directory and re-checked, with identical results.
- **Member embedding norms differ:** the mean norms are M1 124, M2 147, M3 141, M4 84. A raw-mean ensemble therefore weights M4 less than the others; this is a consequence of the raw mean being what was asked for.

## Expected duration

THINGS-H alone took 477.11 s on the board. Local CPU inference cost per member is about the same for both modes (0.6–0.8 s per 64-window batch). Scaling the whole 477 s linearly with member count gives an upper bound, because part of the 477 s is fixed overhead (data, loading).

| zip | linear upper bound | margin to 2400 s |
|---|---|---|
| zA | ~954 s | — |
| zB | ~477 s | — |
| zC | ~1,908 s | about 80% of the limit ⚠ |

zC is the only zip with a real risk of exceeding 2400 s, for example on a slower or busier worker. It also loads 4 REVE models: 4.2 GB RSS on CPU here, and roughly 1.1 GB of fp32 weights on the GPU.

## What a result would mean

- **zA vs things_submission (0.38):** this tests whether averaging two harness-mode THINGS-H runs (epochs 3 and 5 of differently scheduled trainings) beats the single model. The two runs are correlated, so a gain under ~0.01 is within board noise (one partition, one seed).
- **zB:** this gives the teammate weights' own warm-up score under their own Solver logic, now with channels selected by name. Compare it with 0.38 (ours) and 0.30 (B04 as reported by Adi). It identifies whether the new teammate model is better than ours on THINGS.
- **zC vs zA:** this tests whether adding the plain-mode teammate models helps. A drop would suggest the plain members (different preprocessing, lower or unknown quality) dilute the ensemble.
- **Sealed phase:** all of this is warm-up only (THINGS-EEG2, 63 research-grade channels). It says little about the sealed 32-ch Emotiv phase, where none of these 63-ch models can run.

## Copy to the Mac

Run on the Mac. This assumes the same SSH route you normally use to reach `dgx-login01` (10.59.121.172), for example on campus or over VPN.

```bash
mkdir -p ~/Downloads/warmup_zips
scp se24ucse119@10.59.121.172:'~/warmup_zips/zA_things_h_ep10.zip' ~/Downloads/warmup_zips/
scp se24ucse119@10.59.121.172:'~/warmup_zips/zB_teammate_reve_full.zip' ~/Downloads/warmup_zips/
scp se24ucse119@10.59.121.172:'~/warmup_zips/zC_all4.zip' ~/Downloads/warmup_zips/
scp se24ucse119@10.59.121.172:'~/neurips2026-eeg-to-image/results/warmup_zips/SHA256SUMS' ~/Downloads/warmup_zips/
cd ~/Downloads/warmup_zips && shasum -a 256 -c SHA256SUMS
```

If you connect through a jump host or an ssh-config alias, replace `se24ucse119@10.59.121.172` with that alias.

## Files created

- `~/adi_sub/things_ep10_load.pt`
- `~/warmup_zips/_build/m2_things_ep10.pt`
- `~/warmup_zips/z*/` (the weight files there are **hard links** to the sources, so don't edit them in place)
- `~/warmup_zips/*.zip`
- `results/warmup_zips/*`

No existing file was modified. No job was queued or cancelled, nothing was submitted and nothing was committed.
