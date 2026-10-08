#!/usr/bin/env python
"""READ-ONLY diagnostic for the Xu2025 'triggers of the same type start at the same time' error.

Run on the login node with the neuralbench env python (pandas only, no neuralbench run):
    ~/miniconda3/envs/neuralbench/bin/python tools/xu2025_cache_diagnose.py [--log LOGFILE]

Tests the three explanations for "my scan says 0 collisions but the job still fails":
  A. wrong parquet scanned   -> lists EVERY Xu2025 cache parquet (full + debug subject_index +
                                _stale + .orig) with its collision count; the debug run reads the
                                `query=subject_index...` cache, a full run reads the plain one.
  B. job reads another folder -> prints CACHE_DIR/SAVE_DIR from ~/.neuralbench/config.json; with
                                --log, finds which parquet actually contains the rows the error printed.
  C. different grouping       -> counts with the segmenter's exact criterion (after filter_stimuli,
                                keys type+timeline+start, keep=False) next to naive variants.
  D. (most common) replayed failure -> lists save/ folders whose job.pkl holds a cached collision
                                error; in default "cached" mode exca returns it without rerunning.
                                Fix: rerun with --retry (or --force).
"""

import argparse
import pickle
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import _xu2025_cache as xc  # noqa: E402


def parse_log(path: str) -> pd.DataFrame:
    """Rows printed under the segmenter ValueError: '<idx>  Image  <timeline>  <start>'."""
    rows = []
    pat = re.compile(r"^\s*(\d+)\s+Image\s+(\S+)\s+(-?[\d.]+)\s*$")
    for line in open(path, errors="replace"):
        m = pat.match(line)
        if m:
            rows.append((int(m.group(1)), m.group(2), float(m.group(3))))
    return pd.DataFrame(rows, columns=["idx", "timeline", "start"]).drop_duplicates()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="job log containing the segmenter ValueError (optional)")
    args = ap.parse_args()

    cfg = xc.nb_config()
    query, qsrc = xc.filter_query()
    print(f"CACHE_DIR = {cfg.get('CACHE_DIR')}\nSAVE_DIR  = {cfg.get('SAVE_DIR')}")
    print(f"filter_stimuli query ({qsrc}):\n  {query}\n")

    logrows = parse_log(args.log) if args.log else None
    if logrows is not None:
        print(f"--log: {len(logrows)} distinct (timeline,start) rows printed by the error "
              "(pandas prints at most ~10; starts are rounded to 6 decimals)\n")

    root = Path(cfg["CACHE_DIR"])
    files = sorted(root.glob("name=Xu2025Alljoined*/cache/data/*.parquet*"))
    files += sorted(root.glob("_stale/name=Xu2025Alljoined*/cache/data/*.parquet*"))
    if not files:
        print("No Xu2025Alljoined cache parquet under CACHE_DIR: the job cannot be reading this "
              "CACHE_DIR (check the config.json the job sees), or the cache was never built.")
    for f in files:
        df = pd.read_parquet(f, columns=["type", "timeline", "start", "label"])
        seg = xc.collision_mask(df, query)
        im = df[df.type == "Image"]
        kind = ("STALE (not used) " if "_stale" in f.parts else "") + (
            "debug cache" if "subject_index" in str(f) else "full cache")
        print(f"[{kind}] {f.relative_to(root)}")
        print(f"   mtime {time.ctime(f.stat().st_mtime)} | rows {len(df):,} | Image {len(im):,}")
        print(f"   segmenter criterion (after filter, keep=False): {int(seg.sum())}"
              f"   <- the job fails iff this is > 0")
        print(f"   naive: all Image keep=False {int(im.duplicated(['timeline','start'], keep=False).sum())}"
              f" | all Image keep=first {int(im.duplicated(['timeline','start']).sum())}"
              f" | start rounded to 3 dp keep=False "
              f"{int(im.assign(start=im.start.round(3)).duplicated(['timeline','start'], keep=False).sum())}")
        if logrows is not None and len(logrows):
            hit = 0
            for tl, st in zip(logrows.timeline, logrows.start):
                sub = im[(im.timeline == tl) & ((im.start - st).abs() < 5e-7)]
                hit += int(len(sub) > 1)
            print(f"   rows from --log found here with >1 Image row: {hit}/{len(logrows)}")
        print()

    import logging

    logging.disable(logging.CRITICAL)  # unpickling a failed exca job logs its full traceback
    save = Path(cfg["SAVE_DIR"])
    print("Cached failures in SAVE_DIR (replayed in default 'cached' mode; rerun with --retry):")
    n = 0
    for jp in sorted(save.glob("*/*/job.pkl")):
        try:
            job = pickle.load(open(jp, "rb"))
            exc = job.exception() if hasattr(job, "exception") else None
        except Exception as e:  # noqa: BLE001
            print(f"   (could not unpickle {jp.parent.name[:60]}: {e!r})")
            continue
        if exc is not None and "start at the same time" in str(exc):
            n += 1
            print(f"   {jp.parent.name[:110]}\n     -> {str(exc).splitlines()[0]}")
    print(f"   {n} folder(s)")


if __name__ == "__main__":
    main()
