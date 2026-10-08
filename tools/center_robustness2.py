"""Robustness of causal running-mean centering and a guarded per-batch centering (ANALYSIS-CENTER-2).

    python tools/center_robustness2.py --run SHO-H-s33=<uid> --run SHO-H-s34=<uid> \
        --train-emb results/center2/train_emb.npz --out results/center2 [--seed 0]

All scores: FULL saved test set (64,754 segments), subject-agg top5 / single-trial top5@250,
MEASURED ON THE TEST SET. Models: each run and ENS = mean of their L2-normalised embeddings.

Orders of the test segments (identical for every model):
  orig         saved NeuralBench order (recordings contiguous)
  shuffle-all  np.random.default_rng(seed).permutation(n)  (same permutation as center1)
  interleave   subjects paired in order of first appearance, (1st,2nd) then (3rd,4th); within a
               pair rows alternate A0,B0,A1,B1,... (each subject keeps its saved order; the longer
               subject's leftover rows follow); so each 64-row batch is 32 + 32 from two subjects

GUARD RULE (fixed before any guarded test score was computed; no other threshold is tried):
  s(batch) = mean pairwise cosine similarity over the i != j pairs of the batch's raw embeddings,
             = (||sum_i u_i||^2 - B) / (B (B - 1)) with u_i = e_i / ||e_i||.
  tau_M    = median of s over the first 100 batches (64 segments each) of NeuralBench's
             SHUFFLED training loader (data seed 33), embedded by the same model M on CPU
             (tools/nb_cpu_check.py); for ENS, of the ENS embeddings of those batches.
  At test time, per 64-row block in the given order: if s(block) > tau_M, subtract the block
  mean and L2-normalise; otherwise return the block's raw embeddings unchanged.
"""

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from center_robustness import blocks_for_order, ema_center  # noqa: E402
from ensemble_eval import (  # noqa: E402
    COL_SINGLE, COL_SUBJ, KEEP, PREFIX, BaseMetric, TestFullRetrievalMetrics,
    WindowPredictionCollector, center, l2n, open_run, read_array, test_full_retrieval_metrics,
)

B = 64


def mean_pairwise_cos(x: np.ndarray) -> float:
    u = l2n(x.astype(np.float64))
    s = u.sum(axis=0)
    return float((s @ s - len(u)) / (len(u) * (len(u) - 1)))


def block_sims(x: np.ndarray, order: np.ndarray) -> np.ndarray:
    return np.array([mean_pairwise_cos(x[order[i:i + B]]) for i in range(0, len(order), B)])


def guarded(x: np.ndarray, order: np.ndarray, tau: float) -> tuple[np.ndarray, float]:
    out = x.copy()
    flags = []
    for i in range(0, len(order), B):
        idx = order[i:i + B]
        xb = x[idx]
        ok = len(idx) > 1 and mean_pairwise_cos(xb) > tau
        if ok:
            out[idx] = l2n(xb - xb.mean(axis=0, dtype=np.float64).astype(np.float32))
        flags.append(ok)
    return out, float(np.mean(flags))


def ema_in_order(x: np.ndarray, order: np.ndarray, decay: float) -> np.ndarray:
    out = np.empty_like(x)
    out[order] = ema_center(x[order], B, decay)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", action="append", required=True, metavar="NAME=UID_FOLDER")
    p.add_argument("--train-emb", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    logging.disable(logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)
    specs = [s.partition("=")[::2] for s in args.run]
    names = [n for n, _ in specs]
    ename = f"ENS[{'+'.join(names)}]"

    # thresholds from training batches only
    tr = np.load(args.train_emb)
    train_models = {"SHO-H-s33": "s33", "SHO-H-s34": "s34"}
    tr_emb = {n: tr[train_models[n]] for n in names}
    tr_emb[ename] = np.mean([l2n(tr_emb[n]) for n in names], axis=0)
    tr_order = np.arange(len(tr["subject_id"]))
    taus, tr_stats = {}, {}
    for m, e in tr_emb.items():
        s = block_sims(e, tr_order)
        taus[m] = float(np.median(s))
        tr_stats[m] = {"n_batches": len(s), "median": taus[m], "min": float(s.min()), "max": float(s.max())}
    subj_tr = pd.Series(tr["subject_id"]).groupby(np.arange(len(tr_order)) // B).nunique()
    print(f"train batches: {len(subj_tr)}, distinct subjects per batch median {subj_tr.median():.0f} "
          f"(min {subj_tr.min()}, max {subj_tr.max()})")
    print("guard thresholds tau (median train-batch mean pairwise cosine):", json.dumps(tr_stats, indent=1))
    json.dump({"rule": __doc__.split("GUARD RULE")[1].strip(), "tau": taus, "train_stats": tr_stats},
              open(args.out / "guard_rule.json", "w"), indent=1)

    cache, keys, meta = open_run(Path(specs[0][1]).expanduser())
    n = len(meta)
    y_true = torch.from_numpy(read_array(cache, keys, WindowPredictionCollector._Y_TRUE_PREFIX, n))
    groups = meta["group"].astype(str).tolist()
    subjects = meta["subject_id"].tolist()
    subj_codes = pd.factorize(meta["subject_id"])[0]

    rng = np.random.default_rng(args.seed)
    shuffle_all = rng.permutation(n)
    first = list(pd.unique(subj_codes))
    inter = []
    for a, b in zip(first[0::2], first[1::2]):
        ia, ib = np.flatnonzero(subj_codes == a), np.flatnonzero(subj_codes == b)
        k = min(len(ia), len(ib))
        pair = np.empty(2 * k, dtype=np.int64)
        pair[0::2], pair[1::2] = ia[:k], ib[:k]
        inter += [pair, ia[k:], ib[k:]]
    interleave = np.concatenate(inter)
    assert sorted(interleave.tolist()) == list(range(n))
    orders = {"orig": np.arange(n), "shuffle-all": shuffle_all, "interleave": interleave}
    for o, order in orders.items():
        c = blocks_for_order(order, B)
        ns = pd.Series(subj_codes).groupby(c).nunique()
        print(f"order {o:12s}: 64-row blocks with 1 subject {float((ns == 1).mean()):.3f}, 2 subjects "
              f"{float((ns == 2).mean()):.3f}, >2 {float((ns > 2).mean()):.3f}")

    configs = pydantic.TypeAdapter(list[BaseMetric]).validate_python(test_full_retrieval_metrics)
    metrics = {PREFIX + m.log_name: m.build() for m in configs if m.log_name in KEEP}

    def score(x):
        res = {}
        for size in (None, 250):
            with torch.no_grad():
                out = TestFullRetrievalMetrics._get_test_full_metrics(
                    y_pred=torch.from_numpy(np.ascontiguousarray(x)), y_true=y_true, groups_pred=groups,
                    subjects_pred=subjects, metrics=metrics, retrieval_set_size=size, step_name="test")
            res.update({k: float(v) for k, v in out.items()})
        return res[COL_SUBJ], res[COL_SINGLE]

    def variants(model, x):
        yield "1 baseline", x, None
        yield "2 ema-0.9 / orig", ema_in_order(x, orders["orig"], 0.9), None
        yield "3 ema-0.9 / shuffle-all", ema_in_order(x, orders["shuffle-all"], 0.9), None
        yield "4 ema-0.9 / interleave", ema_in_order(x, orders["interleave"], 0.9), None
        for tag, o in (("a", "orig"), ("b", "shuffle-all"), ("c", "interleave")):
            g, frac = guarded(x, orders[o], taus[model])
            yield f"5{tag} guarded batch64 / {o}", g, frac
        for o in orders:
            codes = blocks_for_order(orders[o], B)
            yield f"ref batch64 unguarded / {o}", center(x, codes, int(codes.max()) + 1), None
        yield "6 ema-0.8 / orig", ema_in_order(x, orders["orig"], 0.8), None
        yield "6 ema-0.95 / orig", ema_in_order(x, orders["orig"], 0.95), None

    rows, sims = [], []
    ens = np.zeros((n, 1536), dtype=np.float32)

    def run_model(model, x):
        for o, order in orders.items():
            s = block_sims(x, order)
            sims.append({"model": model, "order": o, "median_sim": float(np.median(s)),
                         "frac_above_tau": float((s > taus[model]).mean()), "tau": taus[model]})
        for v, xv, frac in variants(model, x):
            sa, st = score(xv)
            rows.append({"model": model, "variant": v, "subj_agg_full": sa, "single_full": st,
                         "frac_batches_centered": frac})
            print(f"  {model:12s} {v:34s} subj-agg {sa:.4f}  single {st:.4f}"
                  + (f"  centered {frac:.3f}" if frac is not None else ""), flush=True)

    for i, (name, path) in enumerate(specs):
        if i:
            c, k, m = open_run(Path(path).expanduser())
            for col in ("batch_idx", "group", "subject_id", "timeline"):
                assert (m[col].astype(str).to_numpy() == meta[col].astype(str).to_numpy()).all(), f"{name}: {col}"
        else:
            c, k = cache, keys
        x = read_array(c, k, WindowPredictionCollector._Y_PRED_PREFIX, n)
        ens += l2n(x)
        run_model(name, x)
        del x, c, k
        gc.collect()
    ens /= len(specs)
    run_model(ename, ens)

    t = pd.DataFrame(rows)
    t.to_csv(args.out / "center2_variants.csv", index=False)
    sd = pd.DataFrame(sims)
    sd.to_csv(args.out / "test_block_similarity.csv", index=False)
    print("\ntest 64-row block similarity vs tau (diagnostic, not used to set tau):")
    print(sd.round(4).to_string(index=False))
    t["cell"] = t.subj_agg_full.map("{:.4f}".format) + " / " + t.single_full.map("{:.4f}".format) + \
        t.frac_batches_centered.map(lambda f: "" if pd.isna(f) else f" [{f:.2f}]")
    wide = t.pivot(index="variant", columns="model", values="cell")[[*names, ename]]
    wide = wide.loc[list(dict.fromkeys(t.variant))]
    pd.set_option("display.width", 250)
    print("\nFULL test (64754 segs), MEASURED ON TEST SET; cells = subject-agg top5 / single-trial top5@250 "
          "[fraction of batches centered]")
    print(wide.to_string())
    json.dump({"seed": args.seed, "runs": dict(specs), "tau": taus}, open(args.out / "run_info.json", "w"), indent=1)


if __name__ == "__main__":
    main()
