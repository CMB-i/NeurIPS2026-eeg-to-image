"""Compare the full model dump of the rebuilt sealed_final Experiment with SEALED-A-s33's config.yaml / uid.yaml."""
import logging, re, shutil, tempfile, pathlib, yaml
logging.disable(logging.WARNING)
import neuralbench.experiment_config as ec
from exca import ConfDict
src = pathlib.Path(ec.DEFAULTS_DIR); tmp = pathlib.Path(tempfile.mkdtemp()) / "defaults"
shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("*.job*", "*.bak*", "*.pre*", "__pycache__"))
g, n = re.subn(r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+", "seed:\n  - 33\n", (src / "grid.yaml").read_text(), flags=re.M); assert n == 1
(tmp / "grid.yaml").write_text(g); ec.DEFAULTS_DIR = tmp
from neuralbench.main import Experiment
exp = Experiment(**ec.build_experiment_configs("eeg", "image", model="reve_harness_sealed_final", dataset=None, retry=True, quiet=True)[0])
B = pathlib.Path.home() / "audit_backups/sealedA_s33_25919"
for fname, uid in (("config.yaml", False), ("uid.yaml", True)):
    mine = yaml.safe_load(exp.infra.config(uid=uid, exclude_defaults=uid).to_yaml())
    ran = yaml.safe_load((B / fname).read_text())
    fm, fr = ConfDict(mine).flat(), ConfDict(ran).flat()
    d = [k for k in sorted(set(fm) | set(fr)) if fm.get(k, "<absent>") != fr.get(k, "<absent>")]
    print(f"{fname}: {len(fr)} keys as run, {len(fm)} rebuilt (sealed_final); differing: {len(d)} {d[:10]}")
