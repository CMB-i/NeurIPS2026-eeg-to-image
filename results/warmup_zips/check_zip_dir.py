"""CPU checks for one warm-up ensemble folder (run once per folder):
    python results/warmup_zips/check_zip_dir.py ~/warmup_zips/zC_all4
Fake meta: real 63 THINGS names, sfreq 120, n_times 120, n_chans 63, n_outputs 1536; input randn*3 clipped
to +-20. Checks: shapes B=64/3/1, finite, ensemble == mean(members) (1e-6), B=1 == row 0 of B=64, each
member == its ORIGINAL Solver (harness c649d505... / plain 28a0332f...), shuffled channel order gives the same
output (selection by name), strict load_state_dict for plain members, CPU time per member."""
import importlib.util
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
torch.set_num_threads(8)
REPO = Path(__file__).resolve().parents[2]
H = Path.home()
d = Path(sys.argv[1]).expanduser()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ens_mod = load(d / "submission.py", "ens_solver")
THINGS = ens_mod.THINGS_63
meta = dict(submission_dir=d, device="cpu", ch_names=list(THINGS), sfreq=120.0, n_chans=63, n_times=120, n_outputs=1536)
g = torch.Generator().manual_seed(0)
X = (torch.randn(64, 63, 120, generator=g) * 3).clamp(-20, 20)

t0 = time.time()
model = ens_mod.Solver().load_model(meta)
print(f"{d.name}: members {ens_mod.MEMBERS}; load {time.time() - t0:.1f} s")
out = {B: model.predict(X[:B]) for B in (64, 3, 1)}
for B, o in out.items():
    print(f"  B={B}: shape {tuple(o.shape)} dtype {o.dtype} finite {bool(torch.isfinite(o).all())}")
assert all(tuple(o.shape) == (B, 1536) and torch.isfinite(o).all() for B, o in out.items())

times, indiv = [], []
for m in model.members:
    t = time.time()
    with torch.inference_mode():
        indiv.append(m.predict(X).float())
    times.append(time.time() - t)
mean = torch.stack(indiv).mean(0)
print(f"  ensemble vs mean of members: max|diff| {float((out[64] - mean).abs().max()):.3e}")
print(f"  B=1 vs row 0 of B=64: max|diff| {float((out[1][0] - out[64][0]).abs().max()):.3e}; "
      f"B=3 vs rows 0-2: {float((out[3] - out[64][:3]).abs().max()):.3e}")
print(f"  member output norms (mean): {[round(float(o.norm(dim=1).mean()), 2) for o in indiv]}")
print(f"  CPU time B=64 per member (8 threads): {[round(t, 2) for t in times]} s")

# each member vs its ORIGINAL Solver (unchanged files), input in training channel order
harness_orig = load(REPO / "submission/submission.py", "orig_harness")
plain_orig = load(H / "teammate_sub/reve_full/submission.py", "orig_plain")
for (fname, mode), o in zip(ens_mod.MEMBERS, indiv):
    with tempfile.TemporaryDirectory() as tdir:
        tdir = Path(tdir)
        os.symlink(d / fname, tdir / "weights.pt")
        os.symlink(d / "reve_positions.json", tdir / "reve_positions.json")
        om = (harness_orig if mode == "harness" else plain_orig).Solver().load_model({**meta, "submission_dir": tdir})
        with torch.inference_mode():
            ref = om.predict(X).float()
    print(f"  {fname} ({mode}) vs original {mode} Solver: max|diff| {float((o - ref).abs().max())!r}")
    if mode == "plain":
        sd = torch.load(d / fname, map_location="cpu", weights_only=True)
        m = [mm for mm in model.members if isinstance(mm, ens_mod.PlainByName)][0]
        r = m.model.load_state_dict(sd, strict=True)
        print(f"  {fname}: load_state_dict(strict=True) missing {r.missing_keys} unexpected {r.unexpected_keys} -> passes")

# shuffled + decorated channel names: by-name selection must give identical output
perm = torch.randperm(63, generator=g)
meta_s = {**meta, "ch_names": [f"EEG {THINGS[i]}-REF" for i in perm.tolist()]}
model_s = ens_mod.Solver().load_model(meta_s)
o_s = model_s.predict(X[:, perm])
print(f"  shuffled + 'EEG X-REF' names vs plain order: max|diff| {float((o_s - out[64]).abs().max())!r}")
# missing channel -> loud error
try:
    ens_mod.Solver().load_model({**meta, "ch_names": THINGS[:-1] + ["XX"]})
    print("  missing channel: NO ERROR (unexpected)")
except ValueError as e:
    print(f"  missing channel -> ValueError: {str(e)[:90]}...")
