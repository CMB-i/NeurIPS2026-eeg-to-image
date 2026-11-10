"""LARGE CPU dry-run: resolve reve_harness_large seed 33 (+save_preds, --dataset xu2025alljoined_subjho) from the
pristine installed defaults (running-job backups if present), uid + diff vs SHO-H s33, then build the model through
the installed path (NtReve.build_from_context -> _HarnessReveWrapper -> DownstreamWrapper.build) for 32 Xu2025
channels / 120 samples and forward a dummy batch of 2. Argument: model name (reve_harness_large or reve_harness)."""
import logging, re, shutil, tempfile, pathlib, sys, resource, time, warnings
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import torch
torch.set_num_threads(8)
import neuralbench.experiment_config as ec
from exca import ConfDict
from neuralbench.main import Experiment
from neuralbench.model_factory import _HarnessReveWrapper, build_dummy_batch, init_lazy_layers
from neuraltrain.models.base import BrainModelBuildContext
from neuraltrain.models.reve import _ReveWrapper
MODEL = sys.argv[1]
SRC = pathlib.Path(ec.DEFAULTS_DIR)
def pristine(name):
    baks = sorted(SRC.glob(name + ".job*")); assert len(baks) <= 1, baks
    return (baks[0] if baks else SRC / name).read_text()
CFG, GRID = pristine("config.yaml"), pristine("grid.yaml")
assert not re.search(r"^(eval_only|save_test_predictions):", CFG, flags=re.M)
def build(model, seed, sp):
    tmp = pathlib.Path(tempfile.mkdtemp()) / "defaults"
    shutil.copytree(SRC, tmp, ignore=shutil.ignore_patterns("*.job*", "*.bak*", "*.pre*", "__pycache__"))
    g, n = re.subn(r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+", f"seed:\n  - {seed}\n", GRID, flags=re.M); assert n == 1
    (tmp / "grid.yaml").write_text(g)
    c = CFG
    if sp: c, n = re.subn(r"^seed: (.*)$", r"seed: \1\nsave_test_predictions: true", c, flags=re.M); assert n == 1
    (tmp / "config.yaml").write_text(c); ec.DEFAULTS_DIR = tmp
    confs = ec.build_experiment_configs("eeg", "image", model=model, dataset="xu2025alljoined_subjho", retry=True, quiet=True)
    ec.DEFAULTS_DIR = SRC; assert len(confs) == 1
    exp = Experiment(**confs[0]); return ConfDict(confs[0]).flat(), exp, exp.infra.uid_folder()
def diff(a, b): return {k: (a.get(k, "<absent>"), b.get(k, "<absent>")) for k in sorted(set(a) | set(b)) if a.get(k, "<absent>") != b.get(k, "<absent>")}
flat, exp, uf = build(MODEL, 33, True)
b33 = build("reve_harness", 33, False)
print(f"{MODEL} s33 (+save_preds): uid {uf.name}\n  exists: {uf.exists()}")
print(f"  SHO-H s33 rebuilt uid …{b33[2].name[-8:]} exists={b33[2].exists()} (expect 635444c8)")
d = diff(b33[0], flat); print(f"  vs SHO-H s33: {len(d)} differing keys"); [print(f"    {k}: {x!r} -> {y!r}") for k, (x, y) in d.items()]
XU32 = ["Fp1", "AF3", "F7", "F3", "FC1", "FC5", "T7", "C3", "CP1", "CP5", "P7", "P3", "Pz", "PO3", "O1", "Oz",
        "O2", "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8", "FC6", "FC2", "F4", "F8", "AF4", "Fp2", "Fz", "Cz"]
t = time.time()
ctx = BrainModelBuildContext(n_spatial_locations=32, n_temporal_samples=200, n_outputs=None, frequency=120.0, ch_names=XU32, mesh=None)
bm = exp.brain_model_config.build_from_context(ctx); assert isinstance(bm, _ReveWrapper)
keys_before = list(bm.state_dict()); bm = _HarnessReveWrapper(bm); assert list(bm.state_dict()) == keys_before
class B: data = {"neuro": torch.randn(1, 32, 120), "subject_id": torch.zeros(1, dtype=torch.long), "channel_positions": torch.zeros(1, 32, 3)}
dummy, inp = build_dummy_batch(bm, B, exp.downstream_model_wrapper, XU32)
init_lazy_layers(bm, dummy, inp, exp.downstream_model_wrapper)
wrapped = exp.downstream_model_wrapper.build(bm, dummy, 1536, input_channel_names=XU32)
wrapped.eval()
with torch.no_grad():
    out = wrapped(**{inp: torch.randn(2, 32, 120)})
n = sum(p.numel() for p in wrapped.parameters()); nt = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
print(f"  built in {time.time()-t:.1f}s: REVE embed_dim {bm.model.embed_dim}, heads {bm.model.heads}, depth {bm.model.depth}; "
      f"backbone keys {len(keys_before)}; wrapped params {n:,} (trainable {nt:,})")
print(f"  forward (2, 32, 120) -> {tuple(out.shape)} finite {bool(torch.isfinite(out).all())}")
print(f"  peak host RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GiB")
ok = (not uf.exists()) and set(d) == {"brain_model_config.from_pretrained_name", "save_test_predictions"} and tuple(out.shape) == (2, 1536) \
     if MODEL != "reve_harness" else tuple(out.shape) == (2, 1536)
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
