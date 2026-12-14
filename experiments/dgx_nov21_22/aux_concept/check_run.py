"""Post-run gate: the uid folder with SUFFIX must exist, job.pkl must hold success, and the
listed artefacts must exist. Non-zero exit makes the afterok chain stop."""
import glob, pickle, sys
suffix, need = sys.argv[1], sys.argv[2:]
S = "/dgxa_home/se24ucse119/neuralbench_storage/save/neuralbench.main.Experiment.run,1/"
d = [p for p in glob.glob(S + "*") if p.endswith(suffix)]
if len(d) != 1:
    sys.exit(f"[check_run] expected one folder ending {suffix}, found {len(d)}")
r = pickle.load(open(d[0] + "/job.pkl", "rb"))._result
print(f"[check_run] {d[0]}\n[check_run] job.pkl result: {r[0]}")
if r[0] != "success":
    sys.exit(f"[check_run] FAILED: {str(r)[:2000]}")
for n in need:
    if not glob.glob(f"{d[0]}/{n}"):
        sys.exit(f"[check_run] missing {n}")
    print(f"[check_run] found {n}")
