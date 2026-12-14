# ens2 check

The canonical ensemble solver and its checker now live in `submission/submission_ens2.py` and `submission/check_ens2.py`
(copy of this folder's former `package/submission.py`, sha256 `d9dfc75f41d0ddfe12a9d655901c953b00b78ebba858b0f2ef8d54640ddcd1a4`).
`reve_positions.json` is `submission/reve_positions.json`. The duplicate copies that were here (`incoming`, `s33zip`, `s34zip`,
`unzipped`, `v3single`, `package`) were removed. Results: `checks_42773.log`. To rerun, place `submission_ens2.py` as `submission.py`
in a folder with `weights_a.pt`, `weights_b.pt` and `reve_positions.json`, then `python check_ens2.py <folder>`.
