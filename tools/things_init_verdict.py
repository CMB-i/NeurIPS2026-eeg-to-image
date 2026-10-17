"""THINGS-INIT verdict: full-test scores of THINGS-INIT s33-s36 vs the SHO-H control (CPU only).

    python tools/things_init_verdict.py --out results/things_init \
        --job s33=26833 --job s34=26834 --job s35=<id> --job s36=<id>

Scores every run with tools/ensemble_eval.py, ONE run per invocation (--no-center, peak memory
~4-5 GB), so a missing or broken run cannot take the others down. Writes <out>/scores.csv and
<out>/VERDICT.txt; per-run logs in <out>/eval_<name>.log.

Rule on FULL-test top5_acc_subject-agg (64,754 segments):
  KEEP      mean(s33, s34) >= 0.205 and s33 >= 0.195 and s34 >= 0.195
  DROP      mean(s33, s34) < 0.195
  AMBIGUOUS otherwise (4-seed mean reported, no recommendation)
The control (SHO-H s33/s34/s36 saved predictions) must reproduce 0.1988/0.1800/0.1875 (4 dp),
otherwise VERDICT.txt says CONTROL FAILED and gives no verdict.
"""

import argparse
import csv
import datetime as dt
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SAVE = Path.home() / "neuralbench_storage/save/neuralbench.main.Experiment.run,1"
N_FULL = 64754
CONTROL = {  # name: (uid suffix of the folder holding test_predictions, expected full subj-agg)
    "SHO-H-s33": ("1039-3caa0423", 0.1988),  # EVAL-SHO-H-s33 (eval-only of SHO-H s33 best.ckpt)
    "SHO-H-s34": ("1043-c33b674f", 0.1800),  # EVAL-SHO-H-s34
    "SHO-H-s36": ("950-9273d9ee", 0.1875),   # SHO-H-s36 training run
}
THINGS = {  # uids predicted by the 2026-10-09 CPU dry-run (none existed then)
    "THINGS-INIT-s33": "1026-a33d0d19",
    "THINGS-INIT-s34": "1026-58d69c7e",
    "THINGS-INIT-s35": "1026-57ff746c",
    "THINGS-INIT-s36": "1026-59e71383",
}
COL = "test/full_retrieval/top5_acc_subject-agg"
COL1 = "test/full_retrieval/top5_acc_size=250"
KEEP_MEAN, FLOOR = 0.205, 0.195
CFG_RE = re.compile(r"post-run config check: (\d+) eval_only/save_test_predictions")


def uid_folder(suffix: str) -> Path | None:
    hits = sorted(SAVE.glob(f"*{suffix}"))
    return hits[0] if len(hits) == 1 else None


def job_health(job: str | None) -> str:
    """Summary of logs/nb_<job>.log: start/end lines and the post-run config check."""
    if not job:
        return "no job id"
    log = REPO / "logs" / f"nb_{job}.log"
    if not log.exists():
        return f"logs/nb_{job}.log MISSING"
    txt = log.read_text(errors="replace")
    end = "end line present" if "[nb.sbatch] end=" in txt else "NO end line (failed or killed)"
    m = CFG_RE.findall(txt)
    cfg = f"post-run config check {m[-1]}" if m else "NO post-run config check line (job SIGKILLed or still running)"
    best = re.findall(r"Best epoch: (\d+)", txt)
    return f"{end}; {cfg}; best epoch {best[-1] if best else '?'}"


def score(name: str, folder: Path | None, out: Path) -> dict:
    row = {"run": name, "uid_folder": folder.name[-14:] if folder else "", "status": "", "n_full": "",
           "every8_subj_agg": "", "full_subj_agg": "", "full_single250": ""}
    if folder is None or not (folder / "test_predictions").is_dir():
        row["status"] = "MISSING (no uid folder or no test_predictions)"
        return row
    csv_path, log_path = out / f"eval_{name}.csv", out / f"eval_{name}.log"
    cmd = [sys.executable, str(REPO / "tools/ensemble_eval.py"), "--run", f"{name}={folder}",
           "--no-center", name, "--csv", str(csv_path)]
    with open(log_path, "w") as fh:
        rc = subprocess.run(["/usr/bin/time", "-v", *cmd], stdout=fh, stderr=subprocess.STDOUT, cwd=REPO).returncode
    if rc != 0 or not csv_path.exists():
        row["status"] = f"EVAL FAILED (exit {rc}, see {log_path.name})"
        return row
    rows = {(r["variant"], r["subset"]): r for r in csv.DictReader(open(csv_path))}
    full, e8 = rows.get((name, "full")), rows.get((name, "every8"))
    if full is None:
        row["status"] = "EVAL FAILED (no full row)"
        return row
    row.update(n_full=full["n_seg"], full_subj_agg=f"{float(full[COL]):.6f}",
               full_single250=f"{float(full[COL1]):.6f}",
               every8_subj_agg=f"{float(e8[COL]):.6f}" if e8 else "")
    row["status"] = "ok" if int(full["n_seg"]) == N_FULL else f"PARTIAL ({full['n_seg']} of {N_FULL} segments)"
    return row


def decide(a: float, b: float, mean4: float, n4: int, sd4: float | None = None) -> str:
    """The rule on full-test subject-agg of s33 (a) and s34 (b)."""
    m2 = (a + b) / 2
    if m2 >= KEEP_MEAN and a >= FLOOR and b >= FLOOR:
        return f"KEEP (mean s33,s34 = {m2:.4f} >= {KEEP_MEAN}; s33 {a:.4f}, s34 {b:.4f} both >= {FLOOR})"
    if m2 < FLOOR:
        return f"DROP (mean s33,s34 = {m2:.4f} < {FLOOR})"
    return (f"AMBIGUOUS (mean s33,s34 = {m2:.4f}; s33 {a:.4f}, s34 {b:.4f}); "
            f"4-seed mean {mean4:.4f} (sd {'-' if sd4 is None else f'{sd4:.4f}'}) over {n4} seed(s); no recommendation")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--job", action="append", default=[], metavar="sNN=JOBID")
    p.add_argument("--control-only", action="store_true", help="score only the control (pipeline test)")
    args = p.parse_args()
    out = args.out if args.out.is_absolute() else REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = dict(s.split("=", 1) for s in args.job)

    rows, lines = [], []
    for name, (suffix, want) in CONTROL.items():
        r = score(name, uid_folder(suffix), out)
        r.update(group="control", expected=f"{want:.4f}", job="")
        r["control_ok"] = str(r["status"] == "ok" and round(float(r["full_subj_agg"]), 4) == want)
        rows.append(r)
        print(name, r, flush=True)
    if not args.control_only:
        for name, suffix in THINGS.items():
            job = jobs.get(name.rsplit("-", 1)[1])
            r = score(name, uid_folder(suffix), out)
            r.update(group="things_init", expected="", job=job or "", control_ok="", health=job_health(job))
            rows.append(r)
            print(name, r, flush=True)

    fields = ["run", "group", "job", "status", "n_full", "every8_subj_agg", "full_subj_agg",
              "full_single250", "expected", "control_ok", "uid_folder", "health"]
    with open(out / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    val = {r["run"]: float(r["full_subj_agg"]) for r in rows if r["status"] == "ok"}
    control_ok = all(r["control_ok"] == "True" for r in rows if r["group"] == "control")
    seeds = [f"THINGS-INIT-s{s}" for s in (33, 34, 35, 36)]
    have4 = [val[s] for s in seeds if s in val]
    mean4 = sum(have4) / len(have4) if have4 else None
    sd4 = statistics.stdev(have4) if len(have4) > 1 else None  # sample sd, as in the registry
    ctrl_mean = sum(val.get(n, float("nan")) for n in CONTROL) / len(CONTROL)

    if args.control_only:
        verdict = "CONTROL-ONLY TEST: " + ("control reproduced" if control_ok else "CONTROL FAILED")
    elif not control_ok:
        verdict = "CONTROL FAILED (SHO-H control did not reproduce 0.1988/0.1800/0.1875; no verdict)"
    elif "THINGS-INIT-s33" not in val or "THINGS-INIT-s34" not in val:
        verdict = "INCOMPLETE (s33 and/or s34 has no usable full-test score; no verdict)"
    else:
        verdict = decide(val["THINGS-INIT-s33"], val["THINGS-INIT-s34"], mean4, len(have4), sd4)

    lines.append(f"VERDICT: {verdict}")
    lines.append("")
    import neuralbench  # read-only: job-time edits must all have been restored
    cfg = Path(neuralbench.__file__).parent / "defaults/config.yaml"
    n_bad = len(re.findall(r"^(eval_only|save_test_predictions):", cfg.read_text(), flags=re.M))
    leftovers = sorted(x.name for x in cfg.parent.glob("*.job[0-9]*"))
    lines.append(f"Installed config now: {n_bad} eval_only/save_test_predictions line(s) (0 expected); "
                 f"job backups left: {leftovers or 'none'}")
    lines.append(f"Written {dt.datetime.now().isoformat(timespec='seconds')} by tools/things_init_verdict.py")
    lines.append("Metric: FULL test (64,754 segments) top5_acc_subject-agg, Xu2025 held-out subjects 9/12/15/18.")
    lines.append(f"Rule: KEEP if mean(s33,s34) >= {KEEP_MEAN} and each >= {FLOOR}; DROP if mean < {FLOOR}; else AMBIGUOUS.")
    lines.append("")
    lines.append("Control (SHO-H, plain reve-base init):")
    for r in rows:
        if r["group"] == "control":
            lines.append(f"  {r['run']:16s} full {r['full_subj_agg'] or '-':9s} expected {r['expected']}  "
                         f"reproduced={r['control_ok']}  [{r['status']}]")
    lines.append(f"  control mean {ctrl_mean:.4f}")
    if not args.control_only:
        lines.append("")
        lines.append("THINGS-INIT (SHO-H recipe + -c things_best_load.pt):")
        for r in rows:
            if r["group"] == "things_init":
                lines.append(f"  {r['run']:16s} job {r['job'] or '-':6s} full {r['full_subj_agg'] or '-':9s} "
                             f"every8 {r['every8_subj_agg'] or '-':9s} [{r['status']}]")
                lines.append(f"  {'':16s} log: {r['health']}")
        lines.append(f"  4-seed mean: {f'{mean4:.4f}' if mean4 is not None else '-'} "
                     f"(sample sd {f'{sd4:.4f}' if sd4 is not None else '-'}) "
                     f"over {len(have4)} of 4 seeds with a usable score")
    (out / "VERDICT.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
