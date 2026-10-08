"""Dry-run sealed candidates: resolve config + split from events (no training, no uid folder)."""
import sys, re, shutil, tempfile, pathlib, logging, copy, json, yaml
logging.disable(logging.WARNING)
import pandas as pd
import neuralbench.experiment_config as ec
from neuralbench.registry import _resolve_model_config_path
from exca import ConfDict
src = pathlib.Path(ec.DEFAULTS_DIR); tmp = pathlib.Path(tempfile.mkdtemp()) / "defaults"
shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("*.job*", "*.bak*", "*.pre*", "__pycache__"))
jobbak = sorted(src.glob("grid.yaml.job*")); g = (jobbak[0] if jobbak else src / "grid.yaml").read_text()
g, n = re.subn(r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+", "seed:\n  - 33\n", g, flags=re.M); assert n == 1
(tmp / "grid.yaml").write_text(g)
(tmp / "config.yaml").write_text(re.sub(r"^(eval_only|save_test_predictions):.*\n", "", (src / "config.yaml").read_text(), flags=re.M))
ec.DEFAULTS_DIR = tmp
from neuralbench.main import Experiment
base = dict(ec.load_yaml_config(_resolve_model_config_path("reve_harness")))
results = {}
for cand in sys.argv[1:]:
    if cand == "REF":   # SHO-H as run: reve_harness on the subjho overlay
        conf = ec.build_experiment_configs("eeg", "image", model="reve_harness", dataset="xu2025alljoined_subjho", retry=True, quiet=True)
    else:
        # load as if it sat in models/: !include paths resolve against the file's own folder
        mdir = pathlib.Path(tempfile.mkdtemp())
        (mdir / "channel_mappings").symlink_to(_resolve_model_config_path("reve_harness").parent / "channel_mappings")
        shutil.copy(cand, mdir / pathlib.Path(cand).name)
        model = ConfDict(ec.load_yaml_config(mdir / pathlib.Path(cand).name))
        conf = ec.build_experiment_configs("eeg", "image", model=dict(model), dataset=None, retry=True, quiet=True)
    assert len(conf) == 1
    exp = Experiment(**conf[0]); f = ConfDict(conf[0]).flat()
    srcflat = {k: v for k, v in f.items() if k.startswith("data.study.source")}
    if cand == "REF":
        ref_src, ref_all = srcflat, f
        same_src, diff = True, {}
    else:
        same_src = srcflat == ref_src
        diff = {k: (ref_all.get(k, "<absent>"), f.get(k, "<absent>")) for k in sorted(set(f) | set(ref_all))
                if f.get(k, "<absent>") != ref_all.get(k, "<absent>")}
    print(f"\n===== {pathlib.Path(cand).name}")
    for k in ("data.study.filter_stimuli.query", "data.study.split.test_split_query", "data.study.split.valid_split_by",
              "data.study.split.valid_split_ratio", "data.study.split.valid_random_state", "trainer_config.n_epochs",
              "trainer_config.limit_train_batches", "trainer_config.monitor", "trainer_config.patience", "data.batch_size"):
        print(f"  {k}: {f.get(k)!r}")
    if cand != "REF":
        print("  resolved data.study.source identical to SHO-H's:", same_src)
        print("  full config diff vs SHO-H (REF -> candidate):")
        for k, (a, b) in diff.items(): print(f"    {k}: {a!r} -> {b!r}")
    events = exp.data.study.run()
    im = events[events.type == "Image"]
    subj = lambda s: sorted({int(x.split("/")[-1]) for x in s})
    out = {}
    for sp in ("train", "val", "test"):
        e = im[im.split == sp]
        out[sp] = dict(subjects=subj(e.subject.unique()), n_subjects=e.subject.nunique(), recordings=e.timeline.nunique(),
                       segments=len(e), images=e.filepath.nunique())
        print(f"  {sp:5s}: {out[sp]['n_subjects']:2d} subjects {out[sp]['subjects']}  recordings {out[sp]['recordings']}  segments {out[sp]['segments']}  images {out[sp]['images']}")
    tr = im[im.split.isin(["train", "val"])]
    per = tr.groupby("subject").apply(lambda d: (d.split == "val").groupby(d.timeline).first().mean()).rename(lambda s: int(s.split("/")[-1])).sort_index()
    print("  val fraction of recordings per subject:", {k: round(v, 3) for k, v in per.items()})
    tc = exp.trainer_config; steps = tc.n_epochs * tc.limit_train_batches
    per_epoch = -(-out["train"]["segments"] // exp.data.batch_size)
    print(f"  train batches/epoch available {per_epoch}; cap {tc.limit_train_batches} -> {min(per_epoch, tc.limit_train_batches)} per epoch;"
          f" expected optimizer steps {tc.n_epochs} x {min(per_epoch, tc.limit_train_batches)} = {tc.n_epochs * min(per_epoch, tc.limit_train_batches)}"
          f" ({tc.n_epochs * min(per_epoch, tc.limit_train_batches) * exp.data.batch_size / out['train']['segments']:.2f} passes over train)")
    print(f"  uid: {exp.infra.uid_folder().name}")
    results[pathlib.Path(cand).stem] = dict(splits=out, uid=exp.infra.uid_folder().name, val_frac_per_subject=per.to_dict())
json.dump(results, open(pathlib.Path(sys.argv[-1]).parent / "sealed_dryrun.json", "w"), indent=1, default=str)
