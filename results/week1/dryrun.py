"""WEEK1 CPU dry-run: resolve each variant as `NB_SEED=s NB_SAVE_PREDS=1 sbatch slurm/nb.sbatch eeg image
--dataset xu2025alljoined_subjho -m <model> --retry` would, from a temporary copy of the installed defaults.
Creates no uid folder, loads no data. Prints uid, existence, and the flat resolved-config diff vs SHO-H."""
import logging, re, shutil, tempfile, pathlib, sys
logging.disable(logging.WARNING)
import neuralbench.experiment_config as ec
from exca import ConfDict
from neuralbench.main import Experiment

SRC = pathlib.Path(ec.DEFAULTS_DIR)
CFG = (SRC / "config.yaml").read_text()
assert not re.search(r"^(eval_only|save_test_predictions):", CFG, flags=re.M), "job-time keys present in installed config.yaml"
assert not list(SRC.glob("*.job*")), "stale .job backups in defaults/"
GRID = (SRC / "grid.yaml").read_text()

def build(model, seed, save_preds):
    tmp = pathlib.Path(tempfile.mkdtemp()) / "defaults"
    shutil.copytree(SRC, tmp, ignore=shutil.ignore_patterns("*.job*", "*.bak*", "*.pre*", "__pycache__"))
    g, n = re.subn(r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+", f"seed:\n  - {seed}\n", GRID, flags=re.M); assert n == 1
    (tmp / "grid.yaml").write_text(g)
    c = CFG
    if save_preds:  # same edit as nb.sbatch: sed 's/^seed: \(.*\)$/seed: \1\nsave_test_predictions: true/'
        c, n = re.subn(r"^seed: (.*)$", r"seed: \1\nsave_test_predictions: true", c, flags=re.M); assert n == 1
    (tmp / "config.yaml").write_text(c)
    ec.DEFAULTS_DIR = tmp
    confs = ec.build_experiment_configs("eeg", "image", model=model, dataset="xu2025alljoined_subjho", retry=True, quiet=True)
    ec.DEFAULTS_DIR = SRC
    assert len(confs) == 1
    exp = Experiment(**confs[0])
    return ConfDict(confs[0]).flat(), exp, exp.infra.uid_folder()

def diff(a, b):
    return {k: (a.get(k, "<absent>"), b.get(k, "<absent>")) for k in sorted(set(a) | set(b)) if a.get(k, "<absent>") != b.get(k, "<absent>")}

ok = True
base = {}
print("== predictor sanity: rebuilt SHO-H uids vs known folders")
for seed, sp, want in ((33, False, "635444c8"), (34, False, "70dc0f6e"), (36, True, "9273d9ee")):
    flat, exp, uf = build("reve_harness", seed, sp)
    base[(seed, sp)] = flat
    good = uf.name.endswith(want) and uf.exists()
    ok &= good
    print(f"reve_harness seed {seed} save_preds={sp}: {uf.name[-40:]} exists={uf.exists()} expected …{want}: {'OK' if good else 'FAIL'}")
b33 = base[(33, False)]
for k in ("data.batch_size", "lightning_optimizer_config.optimizer.kwargs.weight_decay", "lightning_optimizer_config.optimizer.lr", "trainer_config.limit_train_batches", "trainer_config.monitor"):
    print(f"  SHO-H s33 resolved {k} = {b33.get(k, '<ABSENT>')!r}")

VARIANTS = {"bs128": ("data.batch_size", 128, lambda e: e.data.batch_size),
            "bs256": ("data.batch_size", 256, lambda e: e.data.batch_size),
            "wd03": ("lightning_optimizer_config.optimizer.kwargs.weight_decay", 0.3,
                     lambda e: e.lightning_optimizer_config.optimizer.kwargs["weight_decay"])}
verdict = {}
for tag, (key, val, getter) in VARIANTS.items():
    for seed in (33, 34):
        print(f"\n== reve_harness_{tag} seed {seed} (NB_SAVE_PREDS=1)")
        flat, exp, uf = build(f"reve_harness_{tag}", seed, True)
        print(f"uid {uf.name}\n  exists: {uf.exists()}")
        d33 = diff(b33, flat)
        print(f"  vs SHO-H s33 (reve_harness seed 33, as trained): {len(d33)} differing keys")
        for k, (x, y) in d33.items(): print(f"    {k}: {x!r} -> {y!r}")
        allowed = {key, "save_test_predictions"} | ({"seed"} if seed != 33 else set())
        dsame = diff(build("reve_harness", seed, True)[0], flat)
        print(f"  vs reve_harness seed {seed} + save_preds: {len(dsame)} differing keys: {list(dsame)}")
        exists_in_base = key in b33
        applied = getter(exp)
        good = (not uf.exists()) and exists_in_base and set(d33) == allowed and list(dsame) == [key] \
               and applied == val and flat.get(key) == val
        print(f"  key {key} exists in SHO-H resolved config: {exists_in_base}; instantiated value {applied!r} (want {val!r})")
        print(f"  -> {'PASS' if good else 'FAIL'}")
        verdict[(tag, seed)] = (good, uf.name)
        ok &= good
print("\nSUMMARY")
for (t, s), (g, u) in verdict.items(): print(f"  {t} s{s}: {'PASS' if g else 'FAIL'}  {u}")
print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
