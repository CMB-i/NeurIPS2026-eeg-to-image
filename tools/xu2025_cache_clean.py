#!/usr/bin/env python
"""Drop colliding Image triggers from the Xu2025Alljoined event caches. Re-runnable.

    PY=~/miniconda3/envs/neuralbench/bin/python
    $PY tools/xu2025_cache_clean.py            # dry run: prints what would be dropped
    $PY tools/xu2025_cache_clean.py --apply    # writes

- First --apply on a file copies it to <file>.orig. Every run then reads from .orig, so
  running it again (or with another --criterion) gives the same result and never compounds.
- --criterion segmenter (default): exactly the rows the segmenter rejects (see _xu2025_cache.py).
  --criterion all-image: the broader rule used on se24ucse119 on 2026-10-02 (578 / 100 rows).
- Writes to a temp file then os.replace (no half-written cache). Keeps the original row index
  (stored as __index_level_0__), the layout our jobs 25321/25365 trained and tested on.
- Refuses to write while one of your Slurm jobs is RUNNING (it may be reading the cache).

This is a WORKAROUND: both rows of a collision are dropped because the true image for that
timestamp is unknown. The proper fix is the loader using the JSON originalStartDatetime timings,
followed by a clean cache rebuild.
"""

import argparse
import getpass
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _xu2025_cache as xc  # noqa: E402


def running_jobs() -> list[str]:
    try:
        out = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-t", "RUNNING", "-o", "%i"],
                             capture_output=True, text=True, timeout=30).stdout
        return out.split()
    except Exception:  # noqa: BLE001
        return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--criterion", choices=["segmenter", "all-image"], default="segmenter")
    ap.add_argument("--file", action="append", help="only this parquet (repeatable)")
    args = ap.parse_args()

    cfg = xc.nb_config()
    query, qsrc = xc.filter_query()
    files = [Path(f) for f in args.file] if args.file else xc.cache_parquets(cfg["CACHE_DIR"])
    print(f"criterion={args.criterion}  filter query ({qsrc}): {query}")
    if args.apply and (jobs := running_jobs()):
        sys.exit(f"Refusing to write: running job(s) {jobs} may be reading the cache.")

    for f in files:
        orig = f.with_name(f.name + ".orig")
        src = orig if orig.exists() else f
        df = pd.read_parquet(src)
        mask = xc.collision_mask(df, query) if args.criterion == "segmenter" else xc.all_image_mask(df)
        out = df[~mask]
        print(f"\n{f}\n   source: {'.orig' if src is orig else 'current file (no .orig yet)'}"
              f" | rows {len(df):,} -> {len(out):,} (drop {int(mask.sum())})")
        print("   dropped by label:", df.loc[mask, "label"].value_counts(dropna=False).to_dict())
        if src is f and mask.sum() == 0:
            print("   nothing to drop and no .orig: leaving the file untouched")
            continue
        if not args.apply:
            continue
        if not orig.exists():
            shutil.copy2(f, orig)
            print(f"   backup written: {orig.name}")
        tmp = f.with_name(f.name + ".tmp")
        out.to_parquet(tmp)
        os.replace(tmp, f)
        print("   written")
    if not args.apply:
        print("\nDry run only. Re-run with --apply to write.")


if __name__ == "__main__":
    main()
