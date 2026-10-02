#!/bin/bash
# Stream a Figshare article to disk: 4 files in parallel, resumable, MD5-checked.
# Replaces neuralfetch's Figshare downloader, which holds whole files in RAM.
#   sbatch slurm/figshare_dl.sbatch 18470912 ~/neuralbench_storage/data/Gifford2022Large/download
#SBATCH -p gpu_student
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=3-00:00:00
#SBATCH -J figdl
#SBATCH -o logs/%x_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate neuralbench
ARTICLE=${1:-18470912}
DEST=${2:-$HOME/neuralbench_storage/data/Gifford2022Large/download}

python - "$ARTICLE" "$DEST" <<'PY'
import sys, hashlib, subprocess, requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

article, dest = sys.argv[1], Path(sys.argv[2]).expanduser()
dest.mkdir(parents=True, exist_ok=True)
files = requests.get(f"https://api.figshare.com/v2/articles/{article}/files?page_size=1000").json()
print(f"{len(files)} files, {sum(f['size'] for f in files)/1e9:.1f} GB → {dest}", flush=True)

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""): h.update(chunk)
    return h.hexdigest()

def get(f):
    out, want = dest / f["name"], f.get("computed_md5") or f.get("supplied_md5")
    for attempt in range(1, 11):
        if not (out.exists() and out.stat().st_size == f["size"]):
            subprocess.run(["wget", "-q", "-c", "--tries=20", "--retry-connrefused", "--waitretry=15",
                            "--read-timeout=120", "-O", str(out), f["download_url"]])
        if out.exists() and out.stat().st_size == f["size"]:
            if not want or md5(out) == want:
                print(f"OK      {f['name']}", flush=True); return True
            print(f"BADMD5  {f['name']} (attempt {attempt})", flush=True); out.unlink()
        else:
            print(f"retry   {f['name']} (attempt {attempt})", flush=True)
    print(f"FAILED  {f['name']}", flush=True); return False

with ThreadPoolExecutor(4) as ex:
    ok = all(ex.map(get, files))
print("ALL DONE" if ok else "SOME FILES FAILED", flush=True)
sys.exit(0 if ok else 1)
PY
