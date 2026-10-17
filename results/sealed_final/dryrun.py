"""CPU dry-run: resolve reve_harness_sealed_a and reve_harness_sealed_final as nb.sbatch NB_SEED=33
would (no --dataset, --retry), print uids, whether each uid folder exists, and the full flat config
diff. Reads installed defaults from a temporary copy; creates no uid folder, loads no data."""
import logging, re, shutil, tempfile, pathlib, yaml
logging.disable(logging.WARNING)
import neuralbench.experiment_config as ec
from exca import ConfDict
src = pathlib.Path(ec.DEFAULTS_DIR); tmp = pathlib.Path(tempfile.mkdtemp()) / "defaults"
shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("*.job*", "*.bak*", "*.pre*", "__pycache__"))
g = (src / "grid.yaml").read_text()
g, n = re.subn(r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+", "seed:\n  - 33\n", g, flags=re.M); assert n == 1
(tmp / "grid.yaml").write_text(g)
cfg = (src / "config.yaml").read_text()
assert not re.search(r"^(eval_only|save_test_predictions):", cfg, flags=re.M), "job-time keys present"
(tmp / "config.yaml").write_text(cfg)
ec.DEFAULTS_DIR = tmp
from neuralbench.main import Experiment
out = {}
for m in ("reve_harness_sealed_a", "reve_harness_sealed_final"):
    confs = ec.build_experiment_configs("eeg", "image", model=m, dataset=None, retry=True, quiet=True)
    assert len(confs) == 1
    exp = Experiment(**confs[0])
    uf = exp.infra.uid_folder()
    out[m] = (ConfDict(confs[0]).flat(), exp)
    print(f"{m}: uid {uf.name}\n    folder {uf}\n    exists: {uf.exists()}  monitor={exp.trainer_config.monitor!r} mode={exp.trainer_config.mode!r}")
a, f = out["reve_harness_sealed_a"][0], out["reve_harness_sealed_final"][0]
diff = {k: (a.get(k, "<absent>"), f.get(k, "<absent>")) for k in sorted(set(a) | set(f)) if a.get(k, "<absent>") != f.get(k, "<absent>")}
print(f"flat keys: sealed_a {len(a)}, sealed_final {len(f)}; differing keys: {len(diff)}")
for k, (x, y) in diff.items(): print(f"  {k}: {x!r} -> {y!r}")
# rebuilt sealed_a vs the config.yaml actually written by SEALED-A-s33 (job 25919)
class L(yaml.SafeLoader): pass
L.add_multi_constructor("", lambda l, s, n: f"<{s}>")
ran = ConfDict(yaml.load(open(pathlib.Path.home() / "audit_backups/sealedA_s33_25919/config.yaml"), Loader=L)).flat()
for name, flat in (("sealed_a(rebuilt)", a), ("sealed_final", f)):
    d = [k for k in sorted(set(ran) | set(flat)) if str(ran.get(k, "<absent>")) != str(flat.get(k, "<absent>"))]
    print(f"{name} vs SEALED-A-s33 config.yaml as run: {len(d)} differing keys" + (": " + ", ".join(d[:15]) if d else ""))
