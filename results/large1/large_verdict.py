"""LARGE: apply the single-seed rule to the latest LARGE row of results/large1/scores.csv -> VERDICT.md.
INTERESTING >= 0.220, AMBIGUOUS 0.200-0.220, DROP < 0.200 (full-test top5_acc_subject-agg, compared at 1e-6
because scores are float32), MISSING if not scored; for MISSING the training log/sacct state say why."""
import csv, os, re, datetime as dt
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("LARGE_OUT", REPO / "results/large1"))
rows = [r for r in csv.DictReader(open(OUT / "scores.csv")) if r["variant"] == "LARGE"] if (OUT / "scores.csv").exists() else []
r = rows[-1] if rows else None
L = ["# WEEK1-LARGE verdict (reve_harness_large, seed 33)", "", f"Written {dt.datetime.now().isoformat(timespec='seconds')}.", ""]
if r and r["status"] == "ok":
    v = round(float(r["full_subj_agg"]), 6)
    verdict = "INTERESTING" if v >= 0.220 else "AMBIGUOUS" if v >= 0.200 else "DROP"
    L += [f"VERDICT {verdict}", "", f"Full-test subject-agg top5 **{v:.4f}** (single-trial {float(r['single_trial']):.4f}); "
          f"SHO-H mean 0.1888 (sd 0.0095) → Δ {v - 0.1888:+.4f} = {(v - 0.1888) / 0.0095:+.1f} SHO-H seed sd.",
          "", "One seed never justifies adopting REVE-large; INTERESTING only justifies replicating (seeds 34+)."]
else:
    why, log = "not scored", Path(os.environ.get("LARGE_LOGS", REPO / "logs")) / f"nb_{r['train_job']}.log" if r and r.get("train_job") else None
    txt = log.read_text(errors="replace") if log and log.exists() else ""
    state = r.get("train_state", "") if r else ""
    if re.search(r"CUDA out of memory|OutOfMemoryError", txt):
        gpu = re.search(r"CUDA device \('NVIDIA [^']*?(MIG \S+|A100[^']*)'\)", txt)
        why = f"GPU OOM (CUDA out of memory) on {gpu.group(1) if gpu else 'unknown slice'}: model does not fit that slice, NOT evidence about accuracy"
    elif "OUT_OF_MEMORY" in state or re.search(r"oom-kill|oom_kill", txt):
        why = "host RAM OOM (Slurm cgroup, 16 GiB): job killed, NOT evidence about accuracy"
    elif "TIMEOUT" in state: why = "time limit reached"
    elif "CANCELLED" in state: why = "cancelled"
    elif re.search(r"\[nb.sbatch\].*(refusing|already in)", txt): why = "nb.sbatch refused to run (config safety)"
    elif state: why = f"training ended {state} without test predictions (read the log)"
    L += ["VERDICT MISSING", "", f"Status: {r['status'] if r else 'no LARGE row'}; train job {r.get('train_job','?') if r else '?'} "
          f"state {state or '?'}. Reason: **{why}**."]
(OUT / "VERDICT.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
