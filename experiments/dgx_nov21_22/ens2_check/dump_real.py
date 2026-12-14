"""Dump real harness test windows (NeuralBench test loader, same path as tools/solver_equivalence.py) in the
training channel order of weights_a.pt, then compare a 1-member Adi ensemble with the shipped v3 Solver."""
import importlib.util, logging, pathlib, sys
import numpy as np, torch
sys.path.insert(0, "/dgxa_home/se24ucse119/neurips2026-eeg-to-image/tools")
from nb_cpu_check import build_experiment, STARTER_KIT
logging.disable(logging.WARNING); torch.set_num_threads(2)
H = pathlib.Path("/dgxa_home/se24ucse119/ens2_check")
exp = build_experiment("/dgxa_home/se24ucse119/adi_sub/sealedA_s33_load.pt")  # dataset xu2025alljoined_subjho, reve_harness
loaders = exp.data.prepare()
sys.path.insert(0, str(STARTER_KIT))
from benchmark_utils.nb_task import _channel_names
ds_names = list(_channel_names(loaders["test"].dataset))
wa = torch.load(H / "unzipped/weights_a.pt", map_location="cpu", weights_only=True)
train = list(wa["ch_names"])
assert sorted(ds_names) == sorted(train), (ds_names, train)
order = [ds_names.index(c) for c in train]
xs = []
for b, batch in enumerate(loaders["test"]):
    xs.append(batch.data["neuro"].float()[:, order]); 
    if sum(len(x) for x in xs) >= 256: break
X = torch.cat(xs)[:256]
np.save(H / "real.npy", X.numpy())
print(f"saved real.npy {tuple(X.shape)} from {b + 1} test batches; dataset order == training order: {ds_names == train}")

def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
adi = load_mod(H / "unzipped/submission.py", "adi_sub")
v3 = load_mod(H / "v3single/submission.py", "v3_sub")
meta = dict(device="cpu", ch_names=train, sfreq=120.0, n_chans=32, n_times=120, n_outputs=1536)
with torch.inference_mode():
    single_v3 = v3.Solver().load_model({**meta, "submission_dir": H / "v3single"}).predict(X)
    one = adi.EnsembleHarness([adi.HarnessReve(wa, {**meta, "submission_dir": H / "unzipped"})]).eval().predict(X)
print("EXTRA (2') 1-member Adi ensemble (weights_a) vs shipped v3 Solver (same weights), real windows, max|diff|: %.3e"
      % float((one - single_v3).abs().max()))
