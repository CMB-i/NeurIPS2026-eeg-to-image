#!/bin/bash
# Text-only results bundle for one scp from the Mac when the queue ends (CPU only, read-only on the repo).
#   sbatch --dependency=afterany:<last job in ~/week1_jobs> slurm/bundle_results.sbatch
# Builds $BUNDLE_DIR/results_bundle_<YYYYMMDD_HHMM>.tar.gz (paths relative to the repo root) with:
#   results/ (minus test_predictions*, *.npy, *.npz, *.pt, *.ckpt, *.pkl, __pycache__), experiments/registry.csv,
#   experiments/*.md, patches/ (minus *.pt, *.ckpt, *.zip), docs/, tools/, slurm/, submission/*.py, and
#   logs/nb_<id>.log + logs/nbcpu_<id>.log for every job id in $JOBS_FILE.
# Also excluded (listed in EXCLUDED.txt inside the bundle): files > 5 MiB, binary files (NUL byte in the
# first 8 KiB), symlinks, missing logs. If the .tar.gz exceeds $MAX_BUNDLE_MB (100), the largest logs are
# dropped one by one until it fits, and EXCLUDED.txt says so. Verifies with `tar -tzf`, then writes
# $BUNDLE_DIR/LATEST.txt (path + sha256). Never overwrites an existing bundle.
# REPO_DIR / JOBS_FILE / BUNDLE_DIR / MAX_BUNDLE_MB may be overridden for offline tests only.
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -J nbcpu
#SBATCH -o logs/%x_%j.log

set -eo pipefail
export REPO_DIR=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
export JOBS_FILE=${JOBS_FILE:-$HOME/week1_jobs}
export BUNDLE_DIR=${BUNDLE_DIR:-$HOME/bundles}
export MAX_BUNDLE_MB=${MAX_BUNDLE_MB:-100}
PY=${BUNDLE_PY:-$HOME/miniconda3/envs/neuralbench/bin/python}
echo "[bundle] job=${SLURM_JOB_ID:-none} node=$(hostname) start=$(date -Is) repo=$REPO_DIR jobs=$JOBS_FILE out=$BUNDLE_DIR"
mkdir -p "$BUNDLE_DIR"
"$PY" -I - <<'PYEOF'
import fnmatch, hashlib, io, os, re, subprocess, sys, tarfile, time
from pathlib import Path

repo = Path(os.environ["REPO_DIR"]).resolve()
out_dir = Path(os.environ["BUNDLE_DIR"])
max_bytes = float(os.environ["MAX_BUNDLE_MB"]) * 1024 * 1024
FILE_LIMIT = 5 * 1024 * 1024
BIN_PAT = ["test_predictions*", "*.npy", "*.npz", "*.pt", "*.ckpt", "*.pkl", "__pycache__", "*.zip"]
CHECK_RE = re.compile(r"(^|/)test_predictions|(^|/)__pycache__(/|$)|\.(npy|npz|pt|ckpt|pkl|zip)$")

excluded = []  # (relpath, reason)
def rel(p): return p.relative_to(repo).as_posix()

def walk(top, deny):
    top = repo / top
    if not top.is_dir():
        excluded.append((rel(top) if top.is_relative_to(repo) else str(top), "directory missing")); return
    for root, dirs, files in os.walk(top, followlinks=False):
        kept = []
        for d in sorted(dirs):
            p = Path(root) / d
            if any(fnmatch.fnmatch(d, pat) for pat in deny):
                excluded.append((rel(p) + "/", "pattern"))
            elif p.is_symlink():
                excluded.append((rel(p) + "/", "symlink"))
            else:
                kept.append(d)
        dirs[:] = kept
        for f in sorted(files):
            p = Path(root) / f
            if any(fnmatch.fnmatch(f, pat) for pat in deny):
                excluded.append((rel(p), "pattern")); continue
            yield p

cands = []
cands += walk("results", ["test_predictions*", "*.npy", "*.npz", "*.pt", "*.ckpt", "*.pkl", "__pycache__"])
cands += [p for p in [repo / "experiments/registry.csv"] if p.exists()]
cands += sorted((repo / "experiments").glob("*.md"))
cands += walk("patches", ["*.pt", "*.ckpt", "*.zip", "__pycache__"])
cands += walk("docs", ["__pycache__"] + BIN_PAT)
cands += walk("tools", ["__pycache__"] + BIN_PAT)
cands += walk("slurm", ["__pycache__"] + BIN_PAT)
cands += sorted((repo / "submission").glob("*.py"))
ids = []
for line in Path(os.environ["JOBS_FILE"]).read_text().splitlines():
    m = re.match(r"^(\d+)\s", line + " ")
    if m and m.group(1) not in ids: ids.append(m.group(1))
for j in ids:
    for name in (f"logs/nb_{j}.log", f"logs/nbcpu_{j}.log"):
        p = repo / name
        if p.exists(): cands.append(p)
        else: excluded.append((name, "log not present (job never used this name or did not start)"))

files = []
for p in cands:
    r = rel(p)
    if p.is_symlink(): excluded.append((r, "symlink")); continue
    if not p.is_file(): excluded.append((r, "not a regular file")); continue
    sz = p.stat().st_size
    if sz > FILE_LIMIT: excluded.append((r, f"larger than 5 MiB ({sz:,} B)")); continue
    with open(p, "rb") as fh:
        if b"\0" in fh.read(8192): excluded.append((r, f"binary (NUL byte), {sz:,} B")); continue
    if CHECK_RE.search(r): excluded.append((r, "pattern")); continue
    files.append((r, p, sz))
files = sorted(dict((r, (r, p, s)) for r, p, s in files).values())
print(f"[bundle] {len(ids)} job ids, {len(files)} files selected ({sum(s for _, _, s in files):,} B raw), {len(excluded)} exclusions")

stamp = time.strftime("%Y%m%d_%H%M")
out = out_dir / f"results_bundle_{stamp}.tar.gz"
n = 1
while out.exists():
    out = out_dir / f"results_bundle_{stamp}_{n}.tar.gz"; n += 1

def build(selection, notes):
    tmp = out.with_name(out.name + ".partial")
    lines = [f"# EXCLUDED from {out.name} (built {time.strftime('%Y-%m-%d %H:%M:%S')})", ""]
    lines += [f"{r}\t{why}" for r, why in excluded] + notes
    blob = ("\n".join(lines) + "\n").encode()
    with tarfile.open(tmp, "w:gz") as tf:
        for r, p, _ in selection:
            tf.add(p, arcname=r, recursive=False)
        ti = tarfile.TarInfo("EXCLUDED.txt"); ti.size = len(blob); ti.mtime = time.time()
        tf.addfile(ti, io.BytesIO(blob))
    return tmp

selection, notes = list(files), []
tmp = build(selection, notes)
while tmp.stat().st_size > max_bytes:
    logs = [f for f in selection if f[0].startswith("logs/")]
    if not logs:
        notes.append(f"WARNING: bundle still {tmp.stat().st_size:,} B > {max_bytes:,.0f} B after dropping all logs")
        tmp = build(selection, notes); break
    big = max(logs, key=lambda f: f[2])
    selection.remove(big)
    notes.append(f"{big[0]}\tdropped to keep the bundle under {os.environ['MAX_BUNDLE_MB']} MB ({big[2]:,} B)")
    tmp = build(selection, notes)
if notes:
    print("[bundle] size cap: " + "; ".join(notes))
os.link(tmp, out); tmp.unlink()  # link fails if out exists: never overwrites

listing = subprocess.run(["tar", "-tzf", str(out)], capture_output=True, text=True, check=True).stdout.splitlines()
bad = [e for e in listing if CHECK_RE.search(e)]
sha = hashlib.sha256(out.read_bytes()).hexdigest()
size = out.stat().st_size
print(f"[bundle] tar -tzf: {len(listing)} entries; entries matching binary patterns: {len(bad)} {bad[:5]}")
print(f"[bundle] {out}  {size:,} B ({size / 2**20:.2f} MiB)  sha256 {sha}")
if bad:
    print("[bundle] FAIL: binary-pattern entries present; LATEST.txt not written"); sys.exit(1)
latest = out_dir / "LATEST.txt"
n = 1
while latest.exists():  # never overwrite: fall back to LATEST_<stamp>[_n].txt
    latest = out_dir / (f"LATEST_{stamp}.txt" if n == 1 else f"LATEST_{stamp}_{n - 1}.txt"); n += 1
if latest.name != "LATEST.txt":
    print(f"[bundle] LATEST.txt exists: not overwriting, writing {latest.name} instead")
with open(latest, "x") as fh:  # "x" fails rather than overwrite
    fh.write(f"{out}\n{sha}\n")
print(f"[bundle] wrote {latest}: {out} {sha}")
PYEOF
echo "[bundle] end=$(date -Is)"
