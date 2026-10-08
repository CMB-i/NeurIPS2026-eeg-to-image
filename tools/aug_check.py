"""CPU check of the AUG-1 patch in neuralbench/model_factory.py (_HarnessReveWrapper).

    python tools/aug_check.py --ckpt ~/adi_sub/shoH_best_load.pt \
        --old-factory ~/miniconda3/envs/neuralbench/lib/python3.12/site-packages/neuralbench/model_factory.py.bak_aug

Builds two NeuralBench models from the same checkpoint on the subjho split: reve_harness (aug off)
and reve_harness_aug1 (aug on), and on the first 2 real test batches checks
  (a) aug off: patched wrapper == the pre-patch _HarnessReveWrapper (loaded from --old-factory and
      sharing the same weights): max diff must be 0.0, in eval and in train mode (dropout disabled)
  (b) aug on: eval output == aug-off eval output (0.0); train output (REVE dropout disabled so only
      the augmentation can change it) differs; augmentation statistics (zeroed channels, shifts)
  (c) state_dict keys of the harness wrapper and of the full model are identical with and without
      aug (so *_load.pt conversion is unchanged)
"""

import argparse
import importlib.machinery
import importlib.util
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nb_cpu_check import build_experiment  # noqa: E402


def build(model: str, ckpt: str, loaders=None):
    import neuralbench.experiment_config as ec
    exp = build_experiment(ckpt)  # sets up the temporary defaults (seed 33)
    if model != "reve_harness":
        from neuralbench.main import Experiment
        conf = ec.build_experiment_configs("eeg", "image", model=model, dataset="xu2025alljoined_subjho",
                                           checkpoint=ckpt, retry=True, quiet=True)
        exp = Experiment(**conf[0])
    loaders = loaders or exp.data.prepare()
    exp.prepare_pl_module(loaders["train"], loaders["val"])
    return exp, loaders


def harness(module):
    from neuralbench.model_factory import _HarnessReveWrapper
    found = [m for m in module.modules() if isinstance(m, _HarnessReveWrapper)]
    assert len(found) == 1, len(found)
    return found[0]


def no_dropout_train(module):
    module.train()
    for m in module.modules():
        if isinstance(m, torch.nn.Dropout):
            m.eval()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--old-factory", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    logging.disable(logging.WARNING)
    torch.set_num_threads(args.threads)
    ckpt = str(args.ckpt.expanduser())

    off, loaders = build("reve_harness", ckpt)
    on, _ = build("reve_harness_aug1", ckpt, loaders)
    m_off, m_on = off._brain_module.model, on._brain_module.model
    h_off, h_on = harness(m_off), harness(m_on)
    print(f"aug off: harness.aug={h_off.aug}; aug on: harness.aug={h_on.aug} params={h_on.aug_params}")

    loader = importlib.machinery.SourceFileLoader("old_factory_mod", str(args.old_factory.expanduser()))
    spec = importlib.util.spec_from_loader("old_factory_mod", loader)  # .bak_aug: explicit loader
    old = importlib.util.module_from_spec(spec)
    old.__package__ = "neuralbench"
    spec.loader.exec_module(old)
    h_old = old._HarnessReveWrapper(h_off)  # same REVE weights / bank / channel indices
    h_old.load_state_dict(h_off.state_dict())

    # (c)
    k_off, k_on, k_old = list(h_off.state_dict()), list(h_on.state_dict()), list(h_old.state_dict())
    full_off, full_on = list(m_off.state_dict()), list(m_on.state_dict())
    print(f"(c) harness wrapper state_dict keys: off {len(k_off)}, on {len(k_on)}, pre-patch {len(k_old)}; "
          f"identical lists: {k_off == k_on == k_old}")
    print(f"(c) full model state_dict keys: off {len(full_off)}, on {len(full_on)}; identical: {full_off == full_on}; "
          f"weights identical after -c load: {all(torch.equal(a, b) for a, b in zip(m_off.state_dict().values(), m_on.state_dict().values()))}")

    rec = []
    orig_aug = type(h_on)._augment

    def recording(self, eeg):
        out = orig_aug(self, eeg)
        rec.append((eeg.detach().clone(), out.detach().clone()))
        return out

    type(h_on)._augment = recording
    d = {"a_eval": 0.0, "a_train": 0.0, "b_eval": 0.0, "b_train_min": float("inf")}
    with torch.no_grad():
        for b, batch in enumerate(loaders["test"]):
            if b == 2:
                break
            X = batch.data["neuro"].float()
            pos = batch.data.get("channel_positions")
            for mode in ("eval", "train"):
                for mm in (h_off, h_old, h_on):
                    mm.eval() if mode == "eval" else no_dropout_train(mm)
                y_off = h_off(X, pos)
                y_old = h_old(X, pos)
                d[f"a_{mode}"] = max(d[f"a_{mode}"], float((y_off - y_old).abs().max()))
                torch.manual_seed(100 + b)
                y_on = h_on(X, pos)
                if mode == "eval":
                    d["b_eval"] = max(d["b_eval"], float((y_on - y_off).abs().max()))
                else:
                    d["b_train_min"] = min(d["b_train_min"], float((y_on - y_off).abs().max()))
            # full NeuralBench path in eval mode (probe included)
            m_off.eval(); m_on.eval()
            full = float((off._brain_module.model_forward(batch) - on._brain_module.model_forward(batch)).abs().max())
            d["b_eval_full_model"] = max(d.get("b_eval_full_model", 0.0), full)
    type(h_on)._augment = orig_aug

    print(f"(a) aug off vs pre-patch wrapper: eval max diff {d['a_eval']!r}, train (no dropout) max diff {d['a_train']!r}")
    print(f"(b) aug on, eval: max diff vs aug off {d['b_eval']!r} (wrapper), {d['b_eval_full_model']!r} (full model incl. probe)")
    print(f"(b) aug on, train (REVE dropout disabled): smallest per-batch max diff vs aug off {d['b_train_min']:.4f} (must be > 0)")
    print(f"(b) _augment called {len(rec)} times (expected 2 = train passes only)")
    for i, (x_in, x_out) in enumerate(rec):
        zero_rows = (x_out.abs().amax(-1) < 0.2).float().mean().item()  # dropped channels carry only N(0, 0.05) noise
        print(f"    call {i}: input {tuple(x_in.shape)}, fraction of channels zeroed+noise {zero_rows:.3f} (p=0.10), "
              f"residual std after removing shift/drop ~ noise: input clamp range [{x_in.min():.2f},{x_in.max():.2f}]")


if __name__ == "__main__":
    main()
