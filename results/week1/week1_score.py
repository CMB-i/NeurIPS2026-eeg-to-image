"""WEEK1: score one run from its saved test predictions and append one row to results/week1/scores.csv.

    python results/week1/week1_score.py --variant bs128 --seed 33 --train-job 27001
    python results/week1/week1_score.py --variant SHO-H --seed 33 --expect 0.19875000417232513

The uid folder comes from results/week1/runs.tsv (written from the CPU dry-run). Scoring is
tools/ensemble_eval.py on that one run (--no-center), full test set, columns
test/full_retrieval/top5_acc_subject-agg (headline) and top5_acc_size=250 (single trial).
status: ok | MISSING (no test_predictions) | SCORE_FAILED (ensemble_eval error) | MISMATCH (control
does not reproduce --expect) | CONFIG_MISMATCH (uid config.yaml lacks the intended value).
"""
import argparse
import csv
import os
import datetime as dt
import fcntl
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("WEEK1_OUT", REPO / "results/week1"))  # override only for testing
SCORES = OUT / "scores.csv"
FIELDS = ["variant", "seed", "uid", "status", "full_subj_agg", "single_trial", "train_job",
          "train_state", "train_elapsed", "gpu", "post_run_check", "refusals", "oom",
          "intended_key", "score_peak_rss_gb", "note", "scored_at"]
INTENDED = {"bs128": ("data", "batch_size", 128), "bs256": ("data", "batch_size", 256),
            "wd03": ("lightning_optimizer_config", "optimizer", "kwargs", "weight_decay", 0.3)}
COL_SUBJ = "test/full_retrieval/top5_acc_subject-agg"
COL_SINGLE = "test/full_retrieval/top5_acc_size=250"


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # sacct can be slow/unavailable; never fail the row for it
        return f"<{type(e).__name__}>"


def train_info(job: str) -> dict:
    info = {"train_job": job}
    acct = sh(["sacct", "-j", job, "-X", "-n", "-P", "-o", "State,Elapsed"]).splitlines()
    info["train_state"], info["train_elapsed"] = (acct[0].split("|") + ["", ""])[:2] if acct else ("<no sacct>", "")
    log = REPO / "logs" / f"nb_{job}.log"
    if not log.exists():
        info.update(gpu="", post_run_check="<no log>", refusals="", oom="")
        return info
    txt = log.read_text(errors="replace")
    gpu = re.search(r"CUDA device \('NVIDIA [^']*?(MIG \S+|A100[^']*)'\)", txt)
    info["gpu"] = gpu.group(1) if gpu else ""
    prc = re.findall(r"post-run config check: (\d+)", txt)
    info["post_run_check"] = prc[-1] if prc else "<absent>"
    ref = [l.strip() for l in txt.splitlines() if l.startswith("[nb.sbatch]") and re.search(
        r"refusing|already in|belongs to running job|failed to set|could not find|restored .* from stale", l)]
    info["refusals"] = " / ".join(ref)
    info["oom"] = "yes" if re.search(r"OutOfMemoryError|CUDA out of memory|oom-kill|OUT_OF_MEMORY", txt) else "no"
    return info


def intended_check(uid: Path, variant: str) -> str:
    if variant not in INTENDED:
        return ""
    cfg = uid / "config.yaml"
    if not cfg.exists():
        return "<no config.yaml>"
    import yaml

    class L(yaml.SafeLoader):
        pass
    L.add_multi_constructor("", lambda l, s, n: f"<{s}>")
    d = yaml.load(cfg.read_text(), Loader=L)
    *path, want = INTENDED[variant]
    for k in path:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return f"{'.'.join(path)}={d!r} ({'OK' if d == want else 'WRONG, want ' + repr(want)})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--train-job", default="")
    ap.add_argument("--expect", type=float, help="control: exact full subject-agg to reproduce")
    a = ap.parse_args()

    runs = list(csv.DictReader(open(OUT / "runs.tsv"), delimiter="\t"))
    match = [r for r in runs if r["variant"] == a.variant and r["seed"] == str(a.seed)]
    assert len(match) == 1, f"{a.variant} s{a.seed}: {len(match)} rows in runs.tsv"
    uid = Path(match[0]["uid_folder"])
    row = {k: "" for k in FIELDS}
    row.update(variant=a.variant, seed=a.seed, uid=uid.name[-13:],
               scored_at=dt.datetime.now().isoformat(timespec="seconds"))
    if a.train_job:
        row.update(train_info(a.train_job))
    row["intended_key"] = intended_check(uid, a.variant)
    name = f"{a.variant}-s{a.seed}"

    if not (uid / "test_predictions").is_dir():
        row.update(status="MISSING", note=f"no {uid.name[-13:]}/test_predictions (uid folder exists: {uid.exists()})")
    else:
        out_csv = OUT / "csv" / f"{name}.csv"
        out_csv.parent.mkdir(exist_ok=True)
        log = OUT / "csv" / f"{name}.log"
        cmd = ["/usr/bin/time", "-v", sys.executable, str(REPO / "tools/ensemble_eval.py"),
               "--run", f"{name}={uid}", "--no-center", name, "--csv", str(out_csv)]
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO).returncode
        txt = log.read_text(errors="replace")
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)
        row["score_peak_rss_gb"] = f"{int(m.group(1)) / 2**20:.2f}" if m else ""
        if rc != 0 or not out_csv.exists():
            row.update(status="SCORE_FAILED", note=f"ensemble_eval rc={rc}, see {log.relative_to(REPO)}")
        else:
            full = [r for r in csv.DictReader(open(out_csv)) if r["variant"] == name and r["subset"] == "full"]
            assert len(full) == 1
            subj, single = float(full[0][COL_SUBJ]), float(full[0][COL_SINGLE])
            row.update(full_subj_agg=repr(subj), single_trial=repr(single), status="ok")
            if a.expect is not None and abs(subj - a.expect) > 1e-9:
                row.update(status="MISMATCH", note=f"expected {a.expect!r}")
            elif a.expect is not None:
                row["note"] = f"control reproduces {a.expect!r}"
    if "WRONG" in row["intended_key"] and row["status"] == "ok":
        row["status"] = "CONFIG_MISMATCH"

    with open(SCORES, "a+", newline="") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        new = fh.read() == ""
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print("[week1_score] " + ", ".join(f"{k}={v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
