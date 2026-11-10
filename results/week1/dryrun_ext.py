"""WEEK1-EXT CPU dry-run (temporary copy of installed defaults; no uid folder, no data).
A: reve_harness_<tag> seeds 35/36 (+save_preds, --dataset xu2025alljoined_subjho), as week1_gated_train would run them.
B: reve_harness_sealed_<tag> seed 33 (no save_preds, no --dataset), as week1_gated_sealed would run it."""
import logging, re, shutil, tempfile, pathlib, sys, yaml
logging.disable(logging.WARNING)
import neuralbench.experiment_config as ec
from exca import ConfDict
from neuralbench.main import Experiment
SRC = pathlib.Path(ec.DEFAULTS_DIR)
def pristine(name):
    """A running nb.sbatch job edits defaults/<name> after copying it to <name>.job<id>: read that copy."""
    baks = sorted(SRC.glob(name + ".job*"))
    assert len(baks) <= 1, baks
    src = baks[0] if baks else SRC / name
    print(f"  reading {name} from {src.name}")
    return src.read_text()
CFG = pristine("config.yaml"); GRID = pristine("grid.yaml")
assert not re.search(r"^(eval_only|save_test_predictions):", CFG, flags=re.M), "job-time keys in installed config.yaml"
CACHE = {}
def build(model, seed, save_preds, dataset):
    k = (model, seed, save_preds, dataset)
    if k in CACHE: return CACHE[k]
    tmp = pathlib.Path(tempfile.mkdtemp()) / "defaults"
    shutil.copytree(SRC, tmp, ignore=shutil.ignore_patterns("*.job*", "*.bak*", "*.pre*", "__pycache__"))
    g, n = re.subn(r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+", f"seed:\n  - {seed}\n", GRID, flags=re.M); assert n == 1
    (tmp / "grid.yaml").write_text(g)
    c = CFG
    if save_preds:
        c, n = re.subn(r"^seed: (.*)$", r"seed: \1\nsave_test_predictions: true", c, flags=re.M); assert n == 1
    (tmp / "config.yaml").write_text(c)
    ec.DEFAULTS_DIR = tmp
    confs = ec.build_experiment_configs("eeg", "image", model=model, dataset=dataset, retry=True, quiet=True)
    ec.DEFAULTS_DIR = SRC
    assert len(confs) == 1
    exp = Experiment(**confs[0]); CACHE[k] = (ConfDict(confs[0]).flat(), exp, exp.infra.uid_folder())
    return CACHE[k]
def diff(a, b): return {k: (a.get(k, "<absent>"), b.get(k, "<absent>")) for k in sorted(set(a) | set(b)) if str(a.get(k, "<absent>")) != str(b.get(k, "<absent>"))}
KEY = {"wd03": ("lightning_optimizer_config.optimizer.kwargs.weight_decay", 0.3, lambda e: e.lightning_optimizer_config.optimizer.kwargs["weight_decay"]),
       "bs128": ("data.batch_size", 128, lambda e: e.data.batch_size), "bs256": ("data.batch_size", 256, lambda e: e.data.batch_size)}
ok = True; out_runs = []
print("== sanity: predictor reproduces existing uids")
for model, seed, sp, ds, want in (("reve_harness", 36, True, "xu2025alljoined_subjho", "9273d9ee"), ("reve_harness_sealed_a", 33, False, None, "d69579ce"),
                                  ("reve_harness_sealed_final", 33, False, None, "d69579ce")):
    _, _, uf = build(model, seed, sp, ds); g = uf.name.endswith(want) and uf.exists(); ok &= g
    print(f"  {model} s{seed}: …{uf.name[-8:]} exists={uf.exists()} want …{want}: {'OK' if g else 'FAIL'}")
print("\n== A: gated seeds 35/36 (subjho, save_preds)")
for tag, (key, val, get) in KEY.items():
    for seed in (35, 36):
        flat, exp, uf = build(f"reve_harness_{tag}", seed, True, "xu2025alljoined_subjho")
        d_same = diff(build("reve_harness", seed, True, "xu2025alljoined_subjho")[0], flat)
        d33 = diff(build("reve_harness", 33, False, "xu2025alljoined_subjho")[0], flat)
        g = (not uf.exists()) and list(d_same) == [key] and set(d33) == {key, "save_test_predictions", "seed"} and get(exp) == val
        ok &= g; out_runs.append((tag, seed, f"reve_harness_{tag}", str(uf)))
        print(f"  {tag} s{seed}: uid …{uf.name[-22:]} exists={uf.exists()} | vs reve_harness s{seed}+preds: {list(d_same)} | vs SHO-H s33: {sorted(d33)} | value {get(exp)!r} -> {'PASS' if g else 'FAIL'}")
print("\n== B: sealed candidates (seed 33, no --dataset, no save_preds)")
class L(yaml.SafeLoader): pass
L.add_multi_constructor("", lambda l, s, n: f"<{s}>")
BAK = pathlib.Path.home() / "audit_backups/sealedA_s33_25919"
RAN = {f: ConfDict(yaml.safe_load((BAK / f).read_text())).flat() for f in ("config.yaml", "uid.yaml")}
def dump(exp, uid):  # same method as results/sealed_final/dump_compare.py
    return ConfDict(yaml.safe_load(exp.infra.config(uid=uid, exclude_defaults=uid).to_yaml())).flat()
sa_exp = build("reve_harness_sealed_a", 33, False, None)[1]
for f, uid in (("config.yaml", False), ("uid.yaml", True)):
    print(f"  method check: rebuilt sealed_a dump vs SEALED-A-s33 {f} as run: {list(diff(RAN[f], dump(sa_exp, uid)))}")
sa = build("reve_harness_sealed_a", 33, False, None)[0]; sf = build("reve_harness_sealed_final", 33, False, None)[0]
print(f"  rebuilt sealed_a vs sealed_final: {list(diff(sa, sf))} (monitor explicit in final; same value on 0.3.1: {sf.get('trainer_config.monitor')!r})")
for tag, (key, val, get) in KEY.items():
    flat, exp, uf = build(f"reve_harness_sealed_{tag}", 33, False, None)
    da, df = diff(sa, flat), diff(sf, flat)
    dr = diff(RAN["config.yaml"], dump(exp, False)); du = diff(RAN["uid.yaml"], dump(exp, True))
    g = (not uf.exists()) and set(da) <= {key, "trainer_config.monitor"} and key in da and list(df) == [key] \
        and set(dr) == {key, "data.target.device"} and set(du) == {key} and get(exp) == val and exp.trainer_config.monitor == "val/batch_top5_acc"
    ok &= g
    print(f"  sealed_{tag}: uid …{uf.name[-22:]} exists={uf.exists()}\n     vs SEALED-A rebuilt: {da}\n     vs sealed_final: {list(df)}\n"
          f"     vs SEALED-A-s33 AS RUN: config.yaml {dr}; uid.yaml {du}\n     monitor {exp.trainer_config.monitor!r}, value {get(exp)!r} -> {'PASS' if g else 'FAIL'}")
if len(sys.argv) > 1:
    pathlib.Path(sys.argv[1]).write_text("".join(f"{t}\t{s}\t{m}\t{u}\n" for t, s, m, u in out_runs))
print("\nALL PASS" if ok else "\nSOME FAIL"); sys.exit(0 if ok else 1)
