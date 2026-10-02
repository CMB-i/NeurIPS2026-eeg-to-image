#!/usr/bin/env python3
"""Summarise a checkpoint: Lightning best.ckpt, or a submission weights.pt.

    python tools/inspect_ckpt.py ~/neuralbench_storage/save/.../best.ckpt
    python tools/inspect_ckpt.py ~/adi_sub/weights.pt --keys 40

Prints top-level metadata, parameter count, key prefixes, and the shapes that
matter for a submission (head, bank_positions, anything channel-shaped).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch


def load_state_dict(path: Path) -> tuple[dict, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    meta = {}
    if isinstance(obj, dict) and "state_dict" in obj:
        meta = {k: v for k, v in obj.items() if k != "state_dict" and not isinstance(v, (dict, list))}
        for k in ("epoch", "global_step"):
            if k in obj:
                meta[k] = obj[k]
        return obj["state_dict"], meta
    if isinstance(obj, dict):
        return obj, meta
    if hasattr(obj, "state_dict"):
        return obj.state_dict(), {"type": type(obj).__name__}
    raise SystemExit(f"unrecognised checkpoint object: {type(obj)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--keys", type=int, default=15, help="how many keys to list from start and end")
    args = ap.parse_args()

    sd, meta = load_state_dict(args.ckpt)
    tensors = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    n_params = sum(v.numel() for v in tensors.values())

    print(f"file        {args.ckpt}  ({args.ckpt.stat().st_size / 1e6:.1f} MB)")
    for k, v in meta.items():
        print(f"{k:<12}{v}")
    print(f"tensors     {len(tensors)}   elements {n_params / 1e6:.2f} M")

    prefixes = Counter(".".join(k.split(".")[:2]) for k in tensors)
    print("\nkey prefixes (first two levels):")
    for p, n in prefixes.most_common(25):
        print(f"  {n:5d}  {p}")

    print("\nsubmission-relevant shapes:")
    for k, v in tensors.items():
        low = k.lower()
        if any(s in low for s in ("head", "position", "pos_", "chan", "projector", "proj.")) and v.ndim <= 2:
            print(f"  {k:<60} {tuple(v.shape)}")

    keys = list(tensors)
    n = args.keys
    print(f"\nfirst {min(n, len(keys))} keys:")
    for k in keys[:n]:
        print(f"  {k:<60} {tuple(tensors[k].shape)}")
    if len(keys) > n:
        print(f"last {min(n, len(keys) - n)} keys:")
        for k in keys[-n:]:
            print(f"  {k:<60} {tuple(tensors[k].shape)}")


if __name__ == "__main__":
    main()
