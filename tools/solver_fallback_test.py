"""Test submission_v3.py's missing-channel fallback on real Xu2025 test data (CPU).

    python tools/solver_fallback_test.py --ckpt ~/adi_sub/shoH_best_load.pt \
        --submission-dir submission --solver submission_v3.py --out results/solver_v3

(a) all 32 channels: max|NeuralBench - Solver| over the first 2 test batches (must be 0.0)
(b) every test window (64,754, subjho split) through the Solver with 0, 1 and 3 training channels
    removed from the input (channels drawn once with --seed): subject-agg / single-trial top5 via
    NeuralBench's own metric code, and the cosine similarity of each window's embedding with vs
    without the missing channels
(c) 5 channels removed: load_model must raise ValueError
Installed files are only read; no uid folder is created.
"""

import argparse
import importlib.util
import json
import logging
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pydantic
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_eval import (  # noqa: E402
    COL_SINGLE, COL_SUBJ, KEEP, PREFIX, BaseMetric, TestFullRetrievalMetrics, test_full_retrieval_metrics,
)
from nb_cpu_check import STARTER_KIT, build_experiment  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--submission-dir", type=Path, required=True)
    p.add_argument("--solver", default="submission_v3.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--max-batches", type=int, default=None, help="limit (b) for a quick run")
    args = p.parse_args()
    logging.disable(logging.WARNING)
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    sub = args.submission_dir.expanduser()

    exp = build_experiment(str(args.ckpt.expanduser()))
    loaders = exp.data.prepare()
    exp.prepare_pl_module(loaders["train"], loaders["val"])
    nb_model = exp._brain_module.eval()
    sys.path.insert(0, str(STARTER_KIT))
    from benchmark_utils.nb_task import _channel_names
    ch = _channel_names(loaders["test"].dataset)

    spec = importlib.util.spec_from_file_location("v3", sub / args.solver)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def load(names, n_chans, n_times=120):
        meta = dict(submission_dir=sub, device="cpu", ch_names=list(names), sfreq=120.0,
                    n_chans=n_chans, n_times=n_times, n_outputs=1536)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = mod.Solver().load_model(meta)
        return m, [str(x.message) for x in w if "missing" in str(x.message)]

    rng = random.Random(args.seed)
    drop = {0: [], 1: rng.sample(ch, 1)}
    drop[3] = drop[1] + rng.sample([c for c in ch if c not in drop[1]], 2)
    drop5 = drop[3] + rng.sample([c for c in ch if c not in drop[3]], 2)
    models, keep_idx = {}, {}
    for k, d in drop.items():
        keep = [i for i, c in enumerate(ch) if c not in d]
        keep_idx[k] = torch.tensor(keep)
        models[k], warns = load([ch[i] for i in keep], len(keep))
        print(f"drop {k}: {d}  warning: {warns[0] if warns else '(none)'}", flush=True)

    # (c)
    keep5 = [c for c in ch if c not in drop5]
    try:
        load(keep5, len(keep5))
        res_c = f"NO ERROR with {drop5} removed"
    except ValueError as e:
        res_c = f"ValueError: {str(e)[:150]}"
    print(f"(c) drop 5 {drop5}: {res_c}", flush=True)

    # (a) + (b)
    emb = {k: [] for k in drop}
    y_true, groups, subjects = [], [], []
    a_diff = 0.0
    with torch.no_grad():
        for b, batch in enumerate(loaders["test"]):
            if args.max_batches is not None and b == args.max_batches:
                break
            X = batch.data["neuro"].float()
            for k in drop:
                emb[k].append(models[k].predict(X[:, keep_idx[k]]).numpy())
            if b < 2:
                nb = nb_model.model_forward(batch).float()
                a_diff = max(a_diff, float((nb - torch.from_numpy(emb[0][-1])).abs().max()))
            y_true.append(batch.data["target"].reshape(X.shape[0], -1).float().numpy())
            groups += [str(s.trigger.filepath) for s in batch.segments]
            subjects += batch.data["subject_id"].reshape(-1).tolist()
            if b % 100 == 0:
                print(f"  batch {b}", flush=True)
    print(f"(a) max|NeuralBench - Solver(v3, all 32)| over 2 test batches = {a_diff!r}", flush=True)

    E = {k: np.concatenate(v) for k, v in emb.items()}
    Y = torch.from_numpy(np.concatenate(y_true))
    configs = pydantic.TypeAdapter(list[BaseMetric]).validate_python(test_full_retrieval_metrics)
    metrics = {PREFIX + m.log_name: m.build() for m in configs if m.log_name in KEEP}

    def l2n(x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

    out = {"drop": {k: d for k, d in drop.items()}, "drop5": drop5, "c": res_c, "a_max_diff": a_diff,
           "n_windows": int(len(Y)), "results": {}}
    print(f"\n(b) {len(Y)} test windows; MEASURED ON TEST SET")
    for k in drop:
        res = {}
        for size in (None, 250):
            r = TestFullRetrievalMetrics._get_test_full_metrics(
                y_pred=torch.from_numpy(E[k]), y_true=Y, groups_pred=groups, subjects_pred=subjects,
                metrics=metrics, retrieval_set_size=size, step_name="test")
            res.update({kk: float(v) for kk, v in r.items()})
        cos = (l2n(E[k]) * l2n(E[0])).sum(1)
        out["results"][k] = dict(subj_agg=res[COL_SUBJ], single=res[COL_SINGLE],
                                 cos_mean=float(cos.mean()), cos_min=float(cos.min()))
        print(f"  drop {k} {str(drop[k]):26s} subj-agg {res[COL_SUBJ]:.4f}  single@250 {res[COL_SINGLE]:.4f}  "
              f"cosine vs all-32: mean {cos.mean():.4f} min {cos.min():.4f}")
    json.dump(out, open(args.out / "fallback_test.json", "w"), indent=1)
    np.save(args.out / "emb_all32.npy", E[0])
    print(f"wrote {args.out}/fallback_test.json")


if __name__ == "__main__":
    main()
