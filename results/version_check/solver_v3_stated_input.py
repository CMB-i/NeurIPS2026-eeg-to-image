"""Solver v3 on the stated sealed input (CPU, simulated data, read-only).

    python -I results/version_check/solver_v3_stated_input.py \
        --submission-dir ~/submission_sealedA_s33_v3 --kit ~/tmp/kit

Input as stated in the official Track 01 FAQ: 32 Emotiv channels, 120 Hz, n_times=120
(-0.2..+0.8 s), already baseline-corrected / robust-scaled / clipped at +-20. Simulated
as clipped heavy-tailed noise plus a common evoked component, with ch_names in a
shuffled order and "AFz" given as "Afz". Uses the official CompetSolver base class.
Batch sizes 64, 3 and 1. Nothing is written except stdout.
"""

import argparse
import importlib.util
import sys
import warnings
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--submission-dir", type=Path, required=True)
p.add_argument("--kit", type=Path, required=True)
p.add_argument("--threads", type=int, default=8)
args = p.parse_args()
torch.set_num_threads(args.threads)
sub = args.submission_dir.expanduser()
sys.path.insert(0, str(args.kit.expanduser()))  # official benchmark_utils.base_solver

spec = importlib.util.spec_from_file_location("v3", sub / "submission.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print("CompetSolver base:", mod.CompetSolver)

weights = torch.load(sub / "weights.pt", map_location="cpu", weights_only=True)
train_names = list(weights["ch_names"])
SFREQ, T, C = 120.0, 120, 32

g = torch.Generator().manual_seed(0)
perm = torch.randperm(C, generator=g).tolist()
meta_names = ["Afz" if train_names[i] == "AFz" else train_names[i] for i in perm]


def simulate(n, seed):
    gen = torch.Generator().manual_seed(seed)
    t = torch.arange(T) / SFREQ - 0.2
    evoked = torch.exp(-((t - 0.17) / 0.05) ** 2) - 0.6 * torch.exp(-((t - 0.3) / 0.08) ** 2)
    x = torch.distributions.StudentT(3.0).sample((n, C, T)) * 0.8
    x += 2.0 * torch.randn(n, C, 1, generator=gen) * evoked
    x = x.clamp(-20, 20)
    return x - x[..., : int(0.2 * SFREQ)].mean(-1, keepdim=True)  # baseline -0.2..0 s


def load(names, sfreq=SFREQ, n_times=T):
    meta = dict(submission_dir=sub, device="cpu", ch_names=list(names), sfreq=sfreq,
                n_chans=len(names), n_times=n_times, n_outputs=1536)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = mod.Solver().load_model(meta)
    return m, [str(x.message) for x in w if "REVE-SHO-H" in str(x.message)]


torch.manual_seed(1)
X_train_order = simulate(64, seed=2)          # channels in training order
# Build the input tensor in meta order: column j holds training channel perm[j].
X = X_train_order[:, perm]

m, warn = load(meta_names)
print("meta ch_names (shuffled, 'Afz'):", meta_names)
print("warnings:", warn or "(none)")
print("casefold pairs:", m.casefold_pairs, "| missing:", m.missing_channels)

y64 = m.predict(X)
res = {}
for B in (64, 3, 1):
    y = m.predict(X[:B])
    res[B] = y
    print(f"B={B:<3d} out shape {tuple(y.shape)} dtype {y.dtype} "
          f"finite={bool(torch.isfinite(y).all())} nan={int(torch.isnan(y).sum())} "
          f"inf={int(torch.isinf(y).sum())} norm mean {float(y.norm(dim=1).mean()):.3f}")

print(f"B=3 vs first 3 of B=64: max|diff| = {float((res[3] - y64[:3]).abs().max())!r}")
print(f"B=1 vs sample 0 of B=64: max|diff| = {float((res[1] - y64[:1]).abs().max())!r}")
print(f"B=1 vs sample 0 of B=64: torch.equal = {torch.equal(res[1], y64[:1])}")
for k in (17, 63):
    y1 = m.predict(X[k:k + 1])
    print(f"B=1 sample {k} vs B=64 row {k}: max|diff| = {float((y1 - y64[k:k + 1]).abs().max())!r}")
y64b = m.predict(X)
print(f"repeat call B=64 bit-identical: {torch.equal(y64, y64b)}")

# Same samples given in training order with exact names: channel selection by name.
m_exact, _ = load(train_names)
print(f"shuffled+'Afz' vs training-order exact names: max|diff| = "
      f"{float((m_exact.predict(X_train_order) - y64).abs().max())!r}")

# Reads meta? Change sfreq / n_times in meta only (input unchanged).
m_256, w_256 = load(meta_names, sfreq=256.0, n_times=256)
print(f"meta sfreq=256,n_times=256 (input still 120 samples): warnings {w_256}; "
      f"max|diff| vs 120 Hz meta = {float((m_256.predict(X) - y64).abs().max())!r}")
# Input with a different n_times: the model resamples from X.shape[-1], not meta.
X256 = torch.nn.functional.interpolate(X, size=256, mode="linear", align_corners=False)
y256 = m.predict(X256)
print(f"input with 256 samples: out shape {tuple(y256.shape)}, finite={bool(torch.isfinite(y256).all())}")
