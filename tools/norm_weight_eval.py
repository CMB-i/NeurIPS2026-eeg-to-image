"""Norm-weighting sweep over saved NeuralBench test predictions (modified copy of
tools/ensemble_eval.py).

    python tools/norm_weight_eval.py \
        --run SHO-H-s36=<uid folder> --alpha 0,0.5,1 [--center] \
        [--expect SHO-H-s36=SUBJAGG,SINGLE250] [--csv out.csv]

Only difference from ensemble_eval.py: immediately before every metric call each
prediction row p is rescaled to p / (||p||_2 + 1e-12) ** alpha, once per --alpha value
(variant name gets a "|alpha=<a>" suffix). alpha=0 leaves p unchanged (= ensemble_eval's
raw numbers); alpha=1 is per-trial L2 normalisation. Since the scorer's cosine only
normalises the candidates, alpha only matters where trials are averaged
(subject-agg / instance-agg); per-trial metrics such as top5_acc_size=250 are invariant.
Centering variants are off by default (--center turns them on, as in ensemble_eval).
--expect refers to the alpha=0 row of the named run.

Each <uid folder> must contain test_predictions/ written by WindowPredictionCollector
(nb.sbatch NB_SAVE_PREDS=1). Runs must share the exact test segment order.

Scores come from TestFullRetrievalMetrics._get_test_full_metrics with the task's
test_full_retrieval_metrics, on
  every8 batches with batch_idx % 8 == 0 (what callbacks.py's every-8th-batch patch
         keeps, so this reproduces the numbers in the training logs)
  full   every saved test segment
Columns: top5_acc_subject-agg (retrieval_set_size None, the logged headline) and
top5_acc_size=250 (single trial, retrieval_set_size 250).

Variants
  <run>                       raw predictions of one run
  ENS[a+b+...]                mean of per-model L2-normalised embeddings (subsets whose
                              members are all given with --run)
  <v>|center-batch64          subtract the mean of each consecutive 64-row block in saved
                              order (harness batch size 64), then L2-normalise
  <v>|center-subject          subtract each subject's mean embedding, then L2-normalise
                              (needs all of a subject's trials: upper bound, not deployable)
With --center, centering is applied to every run whose name is not in --no-center, and
to the best ensemble (chosen by full-set subject-agg, i.e. selected on the test set).

Memory: runs are streamed one at a time (float32). Only one y_true is kept; later runs
are compared against it and discarded. Ensembles are running sums of normalised embeddings.
"""

import argparse
import gc
import logging
import os
import sys
import typing as tp
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")  # one progress bar per metric call otherwise

import numpy as np
import pandas as pd
import pydantic
import torch
from exca.cachedict import CacheDict

from neuralbench.callbacks import TestFullRetrievalMetrics, WindowPredictionCollector
from neuralbench.defaults.metrics import test_full_retrieval_metrics
from neuraltrain.metrics import BaseMetric

PREFIX = "test/full_retrieval/"
KEEP = ["top1_acc", "top5_acc", "top1_acc_subject-agg", "top5_acc_subject-agg"]
COL_SUBJ = PREFIX + "top5_acc_subject-agg"
COL_SINGLE = PREFIX + "top5_acc_size=250"
ENSEMBLE_SUBSETS = [
    ["SHO-H-s33", "SHO-H-s34"],
    ["SHO-H-s33", "SHO-H-s34", "SHO-5"],
    ["SHO-H-s33", "SHO-H-s34", "SHO-5", "SHO-3", "SHO-4"],
]
BATCH = 64
SUBSETS = ("every8", "full")


def open_run(uid_folder: Path) -> tuple[CacheDict, set, pd.DataFrame]:
    folder = uid_folder / "test_predictions"
    if not folder.is_dir():
        sys.exit(f"missing {folder}")
    cache = CacheDict(folder=folder)
    keys = set(cache.keys())
    meta = cache[WindowPredictionCollector._METADATA_KEY].reset_index(drop=True)
    for c in ("batch_idx", "subject_id", "group", "dataloader_idx", "timeline"):
        if c not in meta.columns:
            sys.exit(f"{folder}: metadata lacks column {c!r} (has {list(meta.columns)})")
    assert (meta["dataloader_idx"] == 0).all(), "expected a single test dataloader"
    return cache, keys, meta


def read_array(cache: CacheDict, keys: set, prefix: str, n: int) -> np.ndarray:
    """Concatenate chunks into one preallocated float32 array (no 2x concat peak)."""
    chunks = sorted(k for k in keys if k.startswith(prefix))
    if not chunks:
        sys.exit(f"no {prefix}* chunks")
    first = np.asarray(cache[chunks[0]])
    out = np.empty((n,) + first.shape[1:], dtype=np.float32)
    i = 0
    for k in chunks:
        a = first if k == chunks[0] else np.asarray(cache[k])
        out[i : i + len(a)] = a
        i += len(a)
    assert i == n, f"{prefix}: {i} rows vs {n} metadata rows"
    return out


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def norm_weight(x: np.ndarray, alpha: float) -> np.ndarray:
    """p -> p / (||p||_2 + 1e-12) ** alpha, row-wise. alpha=0 returns x unchanged."""
    if alpha == 0:
        return x
    w = (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12) ** alpha
    return (x / w).astype(np.float32, copy=False)


def center(x: np.ndarray, codes: np.ndarray, n_codes: int) -> np.ndarray:
    """Subtract the mean of x within each block code, then L2-normalise."""
    xt = torch.from_numpy(x)
    idx = torch.from_numpy(codes)
    sums = torch.zeros(n_codes, x.shape[1], dtype=torch.float64).index_add_(0, idx, xt.double())
    counts = torch.bincount(idx, minlength=n_codes).clamp(min=1).double()[:, None]
    means = (sums / counts).float()
    out = (xt - means[idx]).numpy()
    return l2n(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, metavar="NAME=UID_FOLDER")
    parser.add_argument("--expect", action="append", default=[], metavar="NAME=SUBJAGG,SINGLE250",
                        help="logged every-8th numbers to reproduce; prints the difference")
    parser.add_argument("--no-center", default="", help="comma-separated runs not to center")
    parser.add_argument("--center", action="store_true",
                        help="also score the centering variants (off by default)")
    parser.add_argument("--alpha", default="0,0.5,1",
                        help="comma-separated norm-weighting exponents (default 0,0.5,1)")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    logging.disable(logging.WARNING)  # retrieval-set-size warnings (200 < 250 images)
    no_center = set(filter(None, args.no_center.split(",")))
    alphas = [float(a) for a in args.alpha.split(",") if a.strip()]
    assert alphas, "--alpha is empty"

    specs = [s.partition("=")[::2] for s in args.run]
    names = [n for n, _ in specs]

    # reference run: metadata + the single y_true copy
    ref_cache, ref_keys, meta = open_run(Path(specs[0][1]).expanduser())
    n = len(meta)
    y_true = read_array(ref_cache, ref_keys, WindowPredictionCollector._Y_TRUE_PREFIX, n)
    groups = meta["group"].astype(str).tolist()
    subjects = meta["subject_id"].tolist()

    # subject-id mapping: each encoded subject_id must be exactly one subject in the timeline
    subj_name = meta["timeline"].str.extract(r"subject=([^,]+)")[0]
    ct = pd.crosstab(meta["subject_id"], subj_name)
    one_to_one = ((ct > 0).sum(axis=1) == 1).all() and ((ct > 0).sum(axis=0) == 1).all()
    print("subject_id -> timeline subject (segments, full test):")
    print(ct.to_string())
    assert one_to_one, "subject_id is not a 1:1 encoding of the timeline subject"
    print("subject_id <-> subject mapping is 1:1")

    batch64 = (np.arange(n) // BATCH).astype(np.int64)
    same = (pd.Series(batch64).groupby(meta["batch_idx"].to_numpy()).nunique() == 1).all()
    print(f"{n} segments, {meta['batch_idx'].nunique()} batches; 64-row blocks coincide with "
          f"saved batch_idx: {bool(same)}")
    subj_codes = pd.factorize(meta["subject_id"])[0].astype(np.int64)
    n_subj = int(subj_codes.max()) + 1

    configs = pydantic.TypeAdapter(list[BaseMetric]).validate_python(test_full_retrieval_metrics)
    metrics = {PREFIX + m.log_name: m.build() for m in configs if m.log_name in KEEP}
    assert len(metrics) == len(KEEP), sorted(metrics)

    masks = {"every8": (meta["batch_idx"] % 8 == 0).to_numpy(), "full": np.ones(n, bool)}
    sub_groups = {k: [g for g, m in zip(groups, mk) if m] for k, mk in masks.items()}
    sub_subjects = {k: [s for s, m in zip(subjects, mk) if m] for k, mk in masks.items()}
    sub_true = {k: torch.from_numpy(np.ascontiguousarray(y_true[mk])) for k, mk in masks.items()}
    every8_counts = pd.Series(subj_name[masks["every8"]]).value_counts().sort_index().to_dict()
    print("every8 segments per subject:", every8_counts)

    rows: list[dict[str, tp.Any]] = []

    def run_variant(v: str, x_in: np.ndarray) -> None:
        for alpha in alphas:
            x = norm_weight(x_in, alpha)
            va = f"{v}|alpha={alpha:g}"
            for sub in SUBSETS:
                mk = masks[sub]
                xs = torch.from_numpy(np.ascontiguousarray(x[mk]))
                res: dict[str, float] = {}
                for size in (None, 250):
                    with torch.no_grad():
                        out = TestFullRetrievalMetrics._get_test_full_metrics(
                            y_pred=xs, y_true=sub_true[sub], groups_pred=sub_groups[sub],
                            subjects_pred=sub_subjects[sub], metrics=metrics,
                            retrieval_set_size=size, step_name="test")
                    res.update({k: float(val) for k, val in out.items()})
                del xs
                rows.append({"variant": va, "base": v, "alpha": alpha, "subset": sub,
                             "n_seg": int(mk.sum()), **res})
                print(f"  {va:50s} {sub:7s} n={int(mk.sum()):6d}  subj-agg {res[COL_SUBJ]:.4f}  "
                      f"single@250 {res[COL_SINGLE]:.4f}", flush=True)
            del x

    ens = {f"ENS[{'+'.join(s)}]": s for s in ENSEMBLE_SUBSETS if all(m in names for m in s)}
    for s in ENSEMBLE_SUBSETS:
        if not all(m in names for m in s):
            print(f"skip ENS[{'+'.join(s)}]: missing {[m for m in s if m not in names]}")
    acc = {v: np.zeros_like(y_true) for v in ens}

    print("\nstreaming runs")
    for i, (name, path) in enumerate(specs):
        if i == 0:
            cache, keys, m = ref_cache, ref_keys, meta
        else:
            cache, keys, m = open_run(Path(path).expanduser())
            for c in ("batch_idx", "group", "subject_id", "timeline"):
                assert (m[c].astype(str).to_numpy() == meta[c].astype(str).to_numpy()).all(), (
                    f"{name}: {c} order differs from {names[0]}")
            yt = read_array(cache, keys, WindowPredictionCollector._Y_TRUE_PREFIX, n)
            dy = float(np.abs(yt - y_true).max())
            del yt
            assert dy < 1e-5, f"{name}: y_true differs from {names[0]} (max {dy})"
            print(f"{name}: segment order identical to {names[0]} (batch_idx, group, subject_id, "
                  f"timeline); y_true max|diff| {dy:.1e}")
        y = read_array(cache, keys, WindowPredictionCollector._Y_PRED_PREFIX, n)
        run_variant(name, y)
        if args.center and name not in no_center:
            run_variant(f"{name}|center-batch64", center(y, batch64, int(batch64.max()) + 1))
            run_variant(f"{name}|center-subject", center(y, subj_codes, n_subj))
        if any(name in s for s in ens.values()):
            yn = l2n(y)
            for v, s in ens.items():
                if name in s:
                    acc[v] += yn
            del yn
        del y, cache, keys
        gc.collect()

    print("\nensembles")
    for v, s in ens.items():
        acc[v] /= len(s)
        run_variant(v, acc[v])
    full = pd.DataFrame([r for r in rows if r["subset"] == "full"])
    if ens and args.center:
        best = full[full.base.isin(list(ens))].set_index("variant")[COL_SUBJ].idxmax()
        best = best.rsplit("|alpha=", 1)[0]
        print(f"best ensemble by full-set subject-agg (TEST-SELECTED): {best}")
        for v in list(acc):
            if v != best:
                del acc[v]
        gc.collect()
        run_variant(f"{best}|center-batch64", center(acc[best], batch64, int(batch64.max()) + 1))
        run_variant(f"{best}|center-subject", center(acc[best], subj_codes, n_subj))

    table = pd.DataFrame(rows)
    order = list(dict.fromkeys(table.variant))
    show = table.pivot_table(index="variant", columns="subset", values=[COL_SUBJ, COL_SINGLE])
    show = show.loc[order, [(COL_SUBJ, "every8"), (COL_SINGLE, "every8"), (COL_SUBJ, "full"), (COL_SINGLE, "full")]]
    show.columns = [f"{'subj-agg top5' if a == COL_SUBJ else 'single top5@250'} [{b}]" for a, b in show.columns]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print("\n" + show.round(4).to_string())

    for spec in args.expect:
        name, _, vals = spec.partition("=")
        want_subj, want_single = (float(v) for v in vals.split(","))
        got = table[(table.base == name) & (table.alpha == 0) & (table.subset == "every8")].iloc[0]
        got_subj, got_single = float(got[COL_SUBJ]), float(got[COL_SINGLE])
        print(f"\nreproduce {name} (every8): subj-agg {got_subj!r} vs logged {want_subj!r} "
              f"diff {got_subj - want_subj:+.3e}; single@250 {got_single!r} vs logged "
              f"{want_single!r} diff {got_single - want_single:+.3e}")

    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f"wrote {args.csv}")

    # verdict per base variant: best alpha on subject-agg, delta vs alpha=0
    print()
    for base in dict.fromkeys(table.base):
        for sub in ("full", "every8"):
            t = table[(table.base == base) & (table.subset == sub)].set_index("alpha")[COL_SUBJ]
            a_best = float(t.idxmax())
            ref = f"{t[a_best] - t[0.0]:+.4f} vs alpha=0 ({t[0.0]:.4f})" if 0.0 in t.index else "(no alpha=0 row)"
            print(f"VERDICT {base} [{sub}]: highest subject-agg top5 at alpha={a_best:g} "
                  f"({t[a_best]:.4f}), {ref}")


if __name__ == "__main__":
    main()
