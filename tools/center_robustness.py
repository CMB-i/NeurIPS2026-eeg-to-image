"""Is per-batch centering real or an artifact of test ordering?  (ANALYSIS-CENTER-1)

    python tools/center_robustness.py --run SHO-H-s33=<uid> --run SHO-H-s34=<uid> \
        --out results/center1 [--seed 0]

Scores every variant on the FULL saved test set (subject-agg top5 and single-trial
top5 @250) for each run and for the mean of their L2-normalised embeddings. All
numbers are measured on the test set; nothing here is a held-out selection.

Variants (blocks are consecutive rows of a given ORDER of the test segments):
  baseline                 no centering
  batchB/orig              subtract each block's mean (B rows, saved order), L2-normalise
  batch64/shuffle-all      same after a global random permutation (blocks mix runs+subjects)
  batch64/shuffle-in-subj  subjects kept in saved order, segments permuted within subject
  global-mean              one mean over the whole test set
  ema-D/orig               causal: batch b subtracts an EMA of the means of batches < b
                           (batch 0 is only normalised); EMA starts at batch 0's mean
  subject                  per-subject mean (upper bound, not deployable)
Also writes the block-composition table (distinct timelines/subjects per block).
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_eval import (  # noqa: E402
    COL_SINGLE,
    COL_SUBJ,
    KEEP,
    PREFIX,
    BaseMetric,
    TestFullRetrievalMetrics,
    WindowPredictionCollector,
    center,
    l2n,
    open_run,
    read_array,
    test_full_retrieval_metrics,
)

BATCH_SIZES = (16, 32, 64, 128, 256)
EMA_DECAYS = (0.9, 0.99)


def blocks_for_order(order: np.ndarray, size: int) -> np.ndarray:
    """Block code of every row when rows are visited in `order`, `size` per block."""
    codes = np.empty(len(order), dtype=np.int64)
    codes[order] = np.arange(len(order)) // size
    return codes


def ema_center(x: np.ndarray, size: int, decay: float) -> np.ndarray:
    out = np.empty_like(x)
    m = None
    for b, s in enumerate(range(0, len(x), size)):
        xb = x[s : s + size]
        out[s : s + size] = xb if m is None else xb - m
        bm = xb.mean(axis=0, dtype=np.float64)
        m = bm if m is None else decay * m + (1 - decay) * bm
    return l2n(out.astype(np.float32))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", action="append", required=True, metavar="NAME=UID_FOLDER")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import logging
    logging.disable(logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)
    specs = [s.partition("=")[::2] for s in args.run]

    cache, keys, meta = open_run(Path(specs[0][1]).expanduser())
    n = len(meta)
    y_true = torch.from_numpy(read_array(cache, keys, WindowPredictionCollector._Y_TRUE_PREFIX, n))
    groups = meta["group"].astype(str).tolist()
    subjects = meta["subject_id"].tolist()
    subj_codes = pd.factorize(meta["subject_id"])[0].astype(np.int64)
    tl_codes = pd.factorize(meta["timeline"])[0]

    # orders (same seed for every model)
    rng = np.random.default_rng(args.seed)
    orig = np.arange(n)
    shuffle_all = rng.permutation(n)
    shuffle_in_subj = np.concatenate([rng.permutation(np.flatnonzero(subj_codes == s))
                                      for s in pd.unique(subj_codes)])
    orders = {"orig": orig, "shuffle-all": shuffle_all, "shuffle-in-subj": shuffle_in_subj}

    # Part C: composition of blocks
    comp = []
    for oname, order in orders.items():
        for size in BATCH_SIZES if oname == "orig" else (64,):
            codes = blocks_for_order(order, size)
            df = pd.DataFrame({"b": codes, "tl": tl_codes, "s": subj_codes})
            per = df.groupby("b").agg(n_tl=("tl", "nunique"), n_subj=("s", "nunique"), rows=("tl", "size"))
            comp.append({"order": oname, "block": size, "n_blocks": len(per),
                         "frac_single_recording": float((per.n_tl == 1).mean()),
                         "frac_single_subject": float((per.n_subj == 1).mean()),
                         "mean_recordings_per_block": float(per.n_tl.mean()),
                         "max_recordings_per_block": int(per.n_tl.max()),
                         "hist_recordings_per_block": per.n_tl.value_counts().sort_index().to_dict()})
    comp_df = pd.DataFrame(comp)
    seg_per_tl = pd.Series(tl_codes).value_counts()
    print(f"{n} segments, {len(seg_per_tl)} recordings (timelines), {len(pd.unique(subj_codes))} subjects; "
          f"segments per recording min/median/max {seg_per_tl.min()}/{int(seg_per_tl.median())}/{seg_per_tl.max()}")
    print("timeline contiguous in saved order:",
          bool((pd.Series(tl_codes).diff().fillna(0) != 0).sum() == len(seg_per_tl) - 1))
    print("\nPart C: block composition")
    print(comp_df.drop(columns="hist_recordings_per_block").round(4).to_string(index=False))
    print("orig/64 histogram (recordings per block -> n blocks):",
          comp_df[(comp_df.order == "orig") & (comp_df.block == 64)].hist_recordings_per_block.iloc[0])
    comp_df.to_csv(args.out / "block_composition.csv", index=False)

    configs = pydantic.TypeAdapter(list[BaseMetric]).validate_python(test_full_retrieval_metrics)
    metrics = {PREFIX + m.log_name: m.build() for m in configs if m.log_name in KEEP}

    def score(x: np.ndarray) -> tuple[float, float]:
        res = {}
        for size in (None, 250):
            with torch.no_grad():
                out = TestFullRetrievalMetrics._get_test_full_metrics(
                    y_pred=torch.from_numpy(np.ascontiguousarray(x)), y_true=y_true,
                    groups_pred=groups, subjects_pred=subjects, metrics=metrics,
                    retrieval_set_size=size, step_name="test")
            res.update({k: float(v) for k, v in out.items()})
        return res[COL_SUBJ], res[COL_SINGLE]

    def variants(x: np.ndarray):
        yield "1 baseline", x
        for size in BATCH_SIZES:
            codes = blocks_for_order(orig, size)
            yield f"{'2' if size == 64 else '5'} batch{size}/orig", center(x, codes, int(codes.max()) + 1)
        for oname, tag in (("shuffle-all", "3"), ("shuffle-in-subj", "4")):
            codes = blocks_for_order(orders[oname], 64)
            yield f"{tag} batch64/{oname}", center(x, codes, int(codes.max()) + 1)
        yield "6 global-mean", center(x, np.zeros(n, dtype=np.int64), 1)
        for d in EMA_DECAYS:
            yield f"7 ema-{d}/orig (causal, B=64)", ema_center(x, 64, d)
        yield "8 subject (upper bound)", center(x, subj_codes, int(subj_codes.max()) + 1)

    rows = []
    ens = np.zeros((n, 1536), dtype=np.float32)
    names = []
    for i, (name, path) in enumerate(specs):
        if i:
            c, k, m = open_run(Path(path).expanduser())
            for col in ("batch_idx", "group", "subject_id", "timeline"):
                assert (m[col].astype(str).to_numpy() == meta[col].astype(str).to_numpy()).all(), f"{name}: {col}"
        else:
            c, k = cache, keys
        x = read_array(c, k, WindowPredictionCollector._Y_PRED_PREFIX, n)
        ens += l2n(x)
        names.append(name)
        for v, xv in variants(x):
            sa, st = score(xv)
            rows.append({"model": name, "variant": v, "subj_agg_full": sa, "single_full": st})
            print(f"  {name:12s} {v:34s} subj-agg {sa:.4f}  single {st:.4f}", flush=True)
            del xv
        del x, c, k
        gc.collect()
    ens /= len(specs)
    ename = f"ENS[{'+'.join(names)}]"
    for v, xv in variants(ens):
        sa, st = score(xv)
        rows.append({"model": ename, "variant": v, "subj_agg_full": sa, "single_full": st})
        print(f"  {ename:12s} {v:34s} subj-agg {sa:.4f}  single {st:.4f}", flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(args.out / "center_variants.csv", index=False)
    wide = t.assign(cell=t.subj_agg_full.map("{:.4f}".format) + " / " + t.single_full.map("{:.4f}".format)) \
        .pivot(index="variant", columns="model", values="cell")
    wide = wide[[*names, ename]].sort_index(key=lambda s: s.map(lambda v: (v.split()[0], v)))
    pd.set_option("display.width", 250)
    print("\nPart B (FULL test, 64754 segs; cells = subject-agg top5 / single-trial top5@250; measured on test set)")
    print(wide.to_string())
    json.dump({"seed": args.seed, "runs": dict(specs)}, open(args.out / "run_info.json", "w"), indent=1)
    print(f"wrote {args.out}/center_variants.csv, block_composition.csv, run_info.json")


if __name__ == "__main__":
    main()
