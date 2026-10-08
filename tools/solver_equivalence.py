"""CPU equivalence check: NeuralBench model (from a *_load.pt) vs a submission folder's Solver.

    python tools/solver_equivalence.py --ckpt ~/adi_sub/sealedA_s33_load.pt \
        --submission-dir ~/submission_sealedA_s33 [--n-test-batches 2]

On the first test batches of NeuralBench's test loader (--dataset; default xu2025alljoined_subjho,
'default' = THINGS-EEG2; harness preprocessing, 120 Hz) it checks, against modules[0].model_forward(batch):
  plain        Solver.predict(X) with the dataset's channel names            -> max diff must be 0.0
  shuffled     input channels permuted, names permuted with them             -> 0.0
  decorated63  the 32 channels embedded in a 63-channel input with names like
               "EEG Cz-REF" plus 31 extra THINGS-EEG2 channels of noise       -> 0.0
  missing      one training channel removed                                   -> Solver must raise ValueError
Configs come from a temporary copy of the installed defaults (grid seed 33); installed files
are only read and no uid folder is created.
"""

import argparse
import importlib.util
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nb_cpu_check import STARTER_KIT, build_experiment  # noqa: E402
from export_submission import THINGS_63  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--submission-dir", type=Path, required=True)
    p.add_argument("--n-test-batches", type=int, default=2)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", default="xu2025alljoined_subjho",
                   help="NeuralBench dataset overlay; 'default' = task default study (THINGS-EEG2)")
    p.add_argument("--model", default="reve_harness", help="model yaml used to build the NeuralBench side")
    args = p.parse_args()
    logging.disable(logging.WARNING)
    torch.set_num_threads(args.threads)
    sub = args.submission_dir.expanduser()

    exp = build_experiment(str(args.ckpt.expanduser()),
                           dataset=None if args.dataset == "default" else args.dataset, model=args.model)
    loaders = exp.data.prepare()
    exp.prepare_pl_module(loaders["train"], loaders["val"])
    nb_model = exp._brain_module.eval()

    sys.path.insert(0, str(STARTER_KIT))
    from benchmark_utils.nb_task import _channel_names

    ch_names = _channel_names(loaders["test"].dataset)
    spec = importlib.util.spec_from_file_location("sub_solver", sub / "submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def load(names, n_chans, n_times):
        meta = dict(submission_dir=sub, device="cpu", ch_names=list(names), sfreq=120.0,
                    n_chans=n_chans, n_times=n_times, n_outputs=1536)
        return mod.Solver().load_model(meta)

    g = torch.Generator().manual_seed(args.seed)
    worst = {"plain": 0.0, "shuffled": 0.0, "decorated63": 0.0}
    missing_ok = None
    with torch.no_grad():
        for b, batch in enumerate(loaders["test"]):
            if b == args.n_test_batches:
                break
            X = batch.data["neuro"].float()
            C, T = X.shape[1], X.shape[2]
            nb = nb_model.model_forward(batch).float()

            out = load(ch_names, C, T).predict(X)
            assert out.dtype == torch.float32 and tuple(out.shape) == (X.shape[0], 1536)
            worst["plain"] = max(worst["plain"], float((nb - out).abs().max()))

            perm = torch.randperm(C, generator=g)
            out = load([ch_names[i] for i in perm], C, T).predict(X[:, perm])
            worst["shuffled"] = max(worst["shuffled"], float((nb - out).abs().max()))

            extra = [c for c in THINGS_63 if c not in ch_names]
            names63 = [f"EEG {c}-REF" for c in ch_names + extra]
            X63 = torch.cat([X, torch.randn(X.shape[0], len(extra), T, generator=g)], dim=1)
            perm63 = torch.randperm(len(names63), generator=g)
            out = load([names63[i] for i in perm63], len(names63), T).predict(X63[:, perm63])
            worst["decorated63"] = max(worst["decorated63"], float((nb - out).abs().max()))

            if missing_ok is None:
                try:
                    load(ch_names[1:], C - 1, T)
                    missing_ok = f"NO ERROR raised with {ch_names[0]} removed"
                except ValueError as e:
                    missing_ok = f"ValueError as expected: {str(e)[:120]}"
            print(f"  test batch {b}: X {tuple(X.shape)} done", flush=True)

    for k, v in worst.items():
        print(f"max|NeuralBench - Solver| {k:12s} = {v!r}")
    print(f"missing channel: {missing_ok}")
    print(f"channel names used (dataset order): {ch_names}")


if __name__ == "__main__":
    main()
