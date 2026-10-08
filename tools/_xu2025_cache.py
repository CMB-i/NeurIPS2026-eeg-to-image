"""Shared helpers for the Xu2025Alljoined cache collision tools (diagnose / clean / verify).

Collision definition = the one NeuralSet's segmenter enforces, nothing else:
neuralset/segments.py (list_segments, ~line 404) raises ValueError when, among the TRIGGER rows
of the events it is given, ``duplicated(subset=["type", "timeline", "start"], keep=False)`` is
non-empty. Exact float equality on ``start``; no rounding, no other grouping.

The events it is given are the cached events AFTER the study transforms. For Xu2025 the only
row-removing transform is ``filter_stimuli`` (QueryEvents) from the dataset yaml; triggers are
``type == "Image"``. So the segmenter-equivalent check on a cache parquet is:
    rows = df.query(filter_stimuli_query); rows = rows[rows.type == "Image"]
    rows.duplicated(["type", "timeline", "start"], keep=False)
Verified on se24ucse119: this gives 160 (full cache) and 60 (debug subject_index cache) on the
uncleaned parquets, exactly the counts in the segmenter's ValueError in our job logs.
"""

import json
import os
from pathlib import Path

import pandas as pd

KEYS = ["type", "timeline", "start"]
STOCK_QUERY = "type != 'Image' or label in ['stim_train', 'stim_test']"


def nb_config() -> dict:
    return json.load(open(os.path.expanduser("~/.neuralbench/config.json")))


def filter_query() -> tuple[str, str]:
    """filter_stimuli query from the INSTALLED xu2025alljoined.yaml (falls back to stock)."""
    try:
        import importlib.util

        import yaml

        # locate the package without importing it (import pulls in torch/braindecode)
        pkg = Path(importlib.util.find_spec("neuralbench").origin).parent
        path = pkg / "tasks/eeg/image/datasets/xu2025alljoined.yaml"
        q = yaml.safe_load(open(path))["data"]["study"]["filter_stimuli"]["query"]
        return q, str(path)
    except Exception as e:  # noqa: BLE001
        return STOCK_QUERY, f"stock query (could not read installed yaml: {e!r})"


def cache_parquets(cache_dir: str, include_stale: bool = False) -> list[Path]:
    """Current (non-.orig) event-cache parquets for Xu2025Alljoined."""
    root = Path(cache_dir)
    out = sorted(root.glob("name=Xu2025Alljoined*/cache/data/*.parquet"))
    if include_stale:
        out += sorted(root.glob("_stale/name=Xu2025Alljoined*/cache/data/*.parquet"))
    return out


def collision_mask(df: pd.DataFrame, query: str) -> pd.Series:
    """Boolean mask over df: rows the segmenter would report as colliding."""
    trig = df.query(query)
    trig = trig[trig.type == "Image"]
    dup = trig.duplicated(subset=KEYS, keep=False)
    mask = pd.Series(False, index=df.index)
    mask.loc[dup[dup].index] = True
    return mask


def all_image_mask(df: pd.DataFrame) -> pd.Series:
    """Broader criterion used on se24ucse119 on 2026-10-02 (all Image rows, before the filter).

    Superset of collision_mask: also drops stim trials that only collided with debug/behav rows
    (578 vs 160 rows on the full cache). Kept only to reproduce that cache exactly.
    """
    im = df.type == "Image"
    mask = pd.Series(False, index=df.index)
    dup = df[im].duplicated(subset=["timeline", "start"], keep=False)
    mask.loc[dup[dup].index] = True
    return mask
