#!/usr/bin/env python
"""Verify the Xu2025Alljoined event caches after xu2025_cache_clean.py. Read-only.

    ~/miniconda3/envs/neuralbench/bin/python tools/xu2025_cache_verify.py [--criterion all-image]

For every current cache parquet that has a .orig, checks:
  1. 0 collisions under the segmenter criterion (the job would not raise);
  2. rows removed == rows the chosen criterion selects in .orig (nothing else lost);
  3. same columns and dtypes as .orig;
  4. every kept row is identical to its .orig row (same index, same values).
Exit code 1 if any check fails. Passing here does NOT prove the job reads these files: the job's
log must show the same Image row counts in its "Dataset summary" (sum over splits).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _xu2025_cache as xc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--criterion", choices=["segmenter", "all-image"], default="segmenter")
    args = ap.parse_args()
    cfg = xc.nb_config()
    query, _ = xc.filter_query()
    ok = True
    for f in xc.cache_parquets(cfg["CACHE_DIR"]):
        orig = f.with_name(f.name + ".orig")
        cur = pd.read_parquet(f)
        res = {"collisions(segmenter)": int(xc.collision_mask(cur, query).sum()) == 0}
        if orig.exists():
            o = pd.read_parquet(orig)
            m = xc.collision_mask(o, query) if args.criterion == "segmenter" else xc.all_image_mask(o)
            exp = o[~m]
            res["rows == orig - dropped"] = len(cur) == len(exp)
            res["columns/dtypes"] = list(cur.columns) == list(o.columns) and (cur.dtypes == o.dtypes).all()
            res["kept rows identical"] = bool(cur.index.equals(exp.index) and cur.equals(exp))
            info = f"orig {len(o):,} -> {len(cur):,} (criterion {args.criterion} expects {len(exp):,})"
        else:
            info = f"no .orig (never cleaned) | rows {len(cur):,}"
        n_img = int((cur.query(query).type == "Image").sum())
        print(f"{f}\n   {info} | Image rows after filter_stimuli: {n_img:,} "
              "(compare with the job's Dataset summary)")
        for k, v in res.items():
            print(f"   {'PASS' if v else 'FAIL'}  {k}")
            ok &= bool(v)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
