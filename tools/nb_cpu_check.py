"""CPU-only NeuralBench checks for ANALYSIS-CENTER-2 (login node, no GPU, no job folders).

1. Training-set embeddings for the centering guard: the first --n-train-batches batches of
   NeuralBench's TRAIN loader (shuffled, data seed 33, batch 64; the order training sees),
   embedded by every --ckpt model. Saved to <out>/train_emb.npz.
2. NeuralBench-vs-Solver equivalence: the first --n-test-batches TEST batches through the
   NeuralBench module of the FIRST --ckpt and through submission/<--solver> (CENTER_MODE "none").

    python tools/nb_cpu_check.py --ckpt s33=~/adi_sub/shoH_best_load.pt \
        --ckpt s34=~/adi_sub/shoH_s34_best_load.pt --out results/center2

The installed defaults are read, never written: configs are built from a temporary copy with
the grid restricted to seed 33 (as nb.sbatch NB_SEED=33 does). Experiment.setup_run() is not
called, so no uid folder is created.
"""

import argparse
import importlib.util
import logging
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
STARTER_KIT = Path.home() / "starter_kit"


def build_experiment(ckpt: str, seed: int = 33, dataset: str | None = "xu2025alljoined_subjho",
                     model: str = "reve_harness"):
    """NeuralBench Experiment for MODEL on DATASET (None = the task default study, e.g. THINGS-EEG2),
    loading CKPT via -c, from a temporary copy of the installed defaults (grid seed SEED)."""
    import neuralbench.experiment_config as ec
    from neuralbench.main import Experiment

    src = Path(ec.DEFAULTS_DIR)
    if not getattr(build_experiment, "_tmp", None):
        tmp = Path(tempfile.mkdtemp()) / "defaults"
        shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("*.job*", "*.bak*", "*.pre*", "__pycache__"))
        jobbak = sorted(src.glob("grid.yaml.job*"))
        g = (jobbak[0] if jobbak else src / "grid.yaml").read_text()
        g, n = re.subn(r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+", f"seed:\n  - {seed}\n", g, flags=re.M)
        assert n == 1
        (tmp / "grid.yaml").write_text(g)
        cfg = (src / "config.yaml").read_text()
        cfg = re.sub(r"^(eval_only|save_test_predictions):.*\n", "", cfg, flags=re.M)  # job-time edits
        (tmp / "config.yaml").write_text(cfg)
        build_experiment._tmp = tmp
    ec.DEFAULTS_DIR = build_experiment._tmp
    confs = ec.build_experiment_configs("eeg", "image", model=model,
                                        dataset=dataset, checkpoint=ckpt,
                                        retry=True, quiet=True)
    assert len(confs) == 1
    return Experiment(**confs[0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", action="append", required=True, metavar="NAME=LOAD_PT")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-train-batches", type=int, default=100)
    p.add_argument("--n-test-batches", type=int, default=2)
    p.add_argument("--solver", default="submission_center.py")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    logging.disable(logging.WARNING)
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    specs = [(n, str(Path(c).expanduser())) for n, _, c in (s.partition("=") for s in args.ckpt)]

    exps = [build_experiment(c) for _, c in specs]
    exp0 = exps[0]
    print(f"data seed {exp0.data.seed}, batch {exp0.data.batch_size}, workers {exp0.data.num_workers}", flush=True)
    loaders = exp0.data.prepare()
    print(f"segments: train {len(loaders['train'].dataset)}, test {len(loaders['test'].dataset)}", flush=True)

    modules = []
    for (name, ckpt), exp in zip(specs, exps):
        exp.prepare_pl_module(loaders["train"], loaders["val"])
        modules.append(exp._brain_module.eval())
        print(f"built NeuralBench module {name} from {ckpt}", flush=True)

    # 1. training-set embeddings (shuffled train loader order)
    embs = {n: [] for n, _ in specs}
    subj = []
    with torch.no_grad():
        for b, batch in enumerate(loaders["train"]):
            if b == args.n_train_batches:
                break
            for (n, _), m in zip(specs, modules):
                embs[n].append(m.model_forward(batch).float().numpy())
            subj.append(batch.data["subject_id"].reshape(-1).numpy())
            if b % 20 == 0:
                print(f"  train batch {b}", flush=True)
    np.savez(args.out / "train_emb.npz", subject_id=np.concatenate(subj),
             **{n: np.concatenate(v) for n, v in embs.items()})
    print(f"saved {args.out / 'train_emb.npz'} ({sum(len(s) for s in subj)} train segments)", flush=True)

    # 2. NeuralBench vs Solver (CENTER_MODE "none") on the first test batches
    sys.path.insert(0, str(STARTER_KIT))
    from benchmark_utils.nb_task import _channel_names

    spec = importlib.util.spec_from_file_location("sub_center", REPO / "submission" / args.solver)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert getattr(mod, "CENTER_MODE", "none") == "none", "solver file must ship CENTER_MODE='none'"
    ch_names = _channel_names(loaders["test"].dataset)
    model = None
    diffs = []
    with torch.no_grad():
        for b, batch in enumerate(loaders["test"]):
            if b == args.n_test_batches:
                break
            X = batch.data["neuro"]
            if model is None:
                meta = dict(submission_dir=REPO / "submission", device="cpu", ch_names=ch_names,
                            sfreq=120.0, n_chans=X.shape[1], n_times=X.shape[-1], n_outputs=1536)
                model = mod.Solver().load_model(meta)
            nb = modules[0].model_forward(batch).float()
            sv = model.predict(X)
            assert sv.dtype == torch.float32 and sv.shape == nb.shape
            diffs.append(float((nb - sv).abs().max()))
            print(f"  test batch {b}: X {tuple(X.shape)}, max|NB - Solver({args.solver}, none)| = {diffs[-1]!r}", flush=True)
    print(f"EQUIVALENCE max diff over {len(diffs)} batches: {max(diffs)!r}")


if __name__ == "__main__":
    main()
