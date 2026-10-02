#!/usr/bin/env python3
"""Pull headline test metrics out of NeuralBench job logs.

    python tools/collect_metrics.py logs/nb_25256.log
    python tools/collect_metrics.py logs/*.log --all        # every test/ metric
    python tools/collect_metrics.py logs/nb_*.log --csv out.csv

One row is printed per completed test pass (a log can contain several seeds).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

HEADLINE = [
    "test/full_retrieval/top5_acc_subject-agg",
    "test/full_retrieval/top5_acc",
    "test/full_retrieval/top1_acc_subject-agg",
    "test/full_retrieval/top10_acc_subject-agg",
    "test/loss",
]
METRIC_RE = re.compile(r"INFO:neuralbench\.main:(test/[^:\s]+):\s*([-+0-9.eE]+)")
SEED_RE = re.compile(r"(?:Seed set to|seed=)\s*(\d+)")
CMD_RE = re.compile(r"\[nb\.sbatch\] neuralbench (.*)|=== neuralbench (.*) ===")
OOM_RE = re.compile(r"oom_kill|OUT_OF_MEMORY|Killed", re.I)


def parse(path: Path) -> tuple[str, list[dict], bool]:
    command, runs, current, seed = "", [], {}, None
    oom = False
    for line in path.read_text(errors="replace").splitlines():
        if not command and (m := CMD_RE.search(line)):
            command = (m.group(1) or m.group(2) or "").strip()
        if m := SEED_RE.search(line):
            seed = m.group(1)
        if OOM_RE.search(line):
            oom = True
        if m := METRIC_RE.search(line):
            key, val = m.group(1), float(m.group(2))
            if key in current:                       # metric repeats → new test pass
                runs.append(current)
                current = {}
            current[key] = val
            current.setdefault("_seed", seed)
    if current:
        runs.append(current)
    return command, runs, oom


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--all", action="store_true", help="print every test/ metric, not just headline ones")
    ap.add_argument("--csv", type=Path, help="also write rows to this CSV")
    args = ap.parse_args()

    rows = []
    for log in args.logs:
        if not log.exists():
            print(f"!! {log} not found", file=sys.stderr)
            continue
        command, runs, oom = parse(log)
        print(f"\n== {log.name}  {command}")
        if oom:
            print("   ⚠ out-of-memory event in log")
        if not runs:
            print("   (no test metrics yet)")
        for i, run in enumerate(runs, 1):
            keys = sorted(k for k in run if not k.startswith("_")) if args.all else [k for k in HEADLINE if k in run]
            print(f"   run {i}  seed={run.get('_seed') or '?'}")
            for k in keys:
                print(f"     {k:<48} {run[k]:.4f}")
            rows.append({"log": log.name, "command": command, "seed": run.get("_seed"),
                         **{k: run[k] for k in keys}})

    if args.csv and rows:
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("log", "command", "seed"), k))
        new = not args.csv.exists()
        with args.csv.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {len(rows)} row(s) → {args.csv}")


if __name__ == "__main__":
    main()
