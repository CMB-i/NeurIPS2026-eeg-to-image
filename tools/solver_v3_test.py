"""Channel-matching tests for submission_v3.py on 2 real Xu2025 test batches (CPU).

    python tools/solver_v3_test.py --ckpt ~/adi_sub/sealedA_s33_load.pt \
        --weights-dir ~/submission_sealedA_s33 --solver submission/submission_v3.py

(a) all 32 names exact                       -> max|NeuralBench - v3| = 0.0
(b) AFz renamed to "Afz" in meta             -> output identical to (a), casefold warning, no zero-fill
(c) two channels renamed to other case + one dropped -> exactly 1 zero-filled channel
(d) two meta names equal after casefold      -> ValueError
(e) 63 channels, "EEG X-REF" names, shuffled -> max|NeuralBench - v3| = 0.0
(f) 5 channels dropped                       -> ValueError
"""

import argparse
import importlib.util
import logging
import sys
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_submission import THINGS_63  # noqa: E402
from nb_cpu_check import STARTER_KIT, build_experiment  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--solver", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    logging.disable(logging.WARNING)
    torch.set_num_threads(args.threads)
    wdir = args.weights_dir.expanduser()

    exp = build_experiment(str(args.ckpt.expanduser()))
    loaders = exp.data.prepare()
    exp.prepare_pl_module(loaders["train"], loaders["val"])
    nb_model = exp._brain_module.eval()
    sys.path.insert(0, str(STARTER_KIT))
    from benchmark_utils.nb_task import _channel_names
    ch = _channel_names(loaders["test"].dataset)

    spec = importlib.util.spec_from_file_location("v3", args.solver)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def load(names, T=120):
        meta = dict(submission_dir=wdir, device="cpu", ch_names=list(names), sfreq=120.0,
                    n_chans=len(names), n_times=T, n_outputs=1536)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = mod.Solver().load_model(meta)
        return m, [str(x.message) for x in w if "REVE-SHO-H" in str(x.message)]

    def expect_error(names, label):
        try:
            load(names)
            return f"{label}: NO ERROR (FAIL)"
        except ValueError as e:
            return f"{label}: ValueError as expected: {str(e)[:140]}"

    g = torch.Generator().manual_seed(0)
    res = {"a": 0.0, "b_vs_a": 0.0, "e": 0.0}
    with torch.no_grad():
        batches = []
        for b, batch in enumerate(loaders["test"]):
            if b == 2:
                break
            batches.append((batch.data["neuro"].float(), nb_model.model_forward(batch).float()))

        m_a, w_a = load(ch)
        print(f"(a) warnings: {w_a or '(none)'}")
        names_b = ["Afz" if c == "AFz" else c for c in ch]
        m_b, w_b = load(names_b)
        print(f"(b) meta has 'Afz'; missing={m_b.missing_channels}; casefold pairs={m_b.casefold_pairs}; warnings: {w_b}")
        i1, i2 = ch.index("Cz"), ch.index("POz")
        drop_c = "P4"
        names_c = [("cz" if c == "Cz" else "poZ" if c == "POz" else c) for c in ch]
        keep_c = [i for i, c in enumerate(ch) if c != drop_c]
        m_c, w_c = load([names_c[i] for i in keep_c])
        print(f"(c) renamed Cz->cz, POz->poZ, dropped {drop_c}: zero-filled count {len(m_c.missing_channels)} "
              f"{m_c.missing_channels}; casefold pairs {m_c.casefold_pairs}")
        for w in w_c:
            print(f"    warning: {w}")
        extra = [c for c in THINGS_63 if c not in ch]
        names63 = [f"EEG {c}-REF" for c in ch + extra]
        perm63 = torch.randperm(len(names63), generator=g)
        m_e, _ = load([names63[i] for i in perm63])

        for X, nb in batches:
            ya = m_a.predict(X)
            res["a"] = max(res["a"], float((nb - ya).abs().max()))
            res["b_vs_a"] = max(res["b_vs_a"], float((m_b.predict(X) - ya).abs().max()))
            yc = m_c.predict(X[:, keep_c])
            assert yc.shape == ya.shape and yc.dtype == torch.float32
            X63 = torch.cat([X, torch.randn(X.shape[0], len(extra), X.shape[-1], generator=g)], dim=1)[:, perm63]
            res["e"] = max(res["e"], float((nb - m_e.predict(X63)).abs().max()))

    print(f"(a) max|NeuralBench - v3| all 32 exact          = {res['a']!r}")
    print(f"(b) max|v3('Afz') - v3(exact)|                   = {res['b_vs_a']!r}")
    print(f"(e) max|NeuralBench - v3| 63 ch 'EEG X-REF'      = {res['e']!r}")
    print("(d) " + expect_error(ch + ["pz"], "meta has 'Pz' and 'pz'"))
    drop5 = ["P4", "P2", "F2", "PO7", "FCz"]
    print("(f) " + expect_error([c for c in ch if c not in drop5], f"dropped {drop5}"))


if __name__ == "__main__":
    main()
