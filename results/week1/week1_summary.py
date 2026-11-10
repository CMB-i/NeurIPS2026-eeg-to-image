"""WEEK1: write results/week1/SUMMARY.md from scores.csv + jobs.tsv (+ sacct). Read-only otherwise.

Rule (full-test top5_acc_subject-agg, seeds 33 and 34, both must be status ok):
  PROMISING  2-seed mean >= 0.209 and each seed > 0.190
  DROP       2-seed mean < 0.195
  AMBIGUOUS  otherwise
  INCOMPLETE a seed is missing / failed / not ok (rule not applied)
"""
import csv
import os
import datetime as dt
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("WEEK1_OUT", REPO / "results/week1"))  # override only for testing
BASE = {"33": 0.1988, "34": 0.1800, "36": 0.1875}  # SHO-H full test, results/ens2/shoH_3seeds_full.csv
VARIANTS = [("wd03", "weight_decay 0.05 -> 0.3"), ("bs128", "batch size 64 -> 128 (2x samples, same 6000-step cap)"),
            ("bs256", "batch size 64 -> 256 (cap not binding: 3310 steps/epoch, 2.2x samples, 0.55x steps)")]


def verdict(a, b):
    # scores are float32 (e.g. 156/800 is stored as 0.19499999284744263): compare at 1e-6
    a, b = round(a, 6), round(b, 6)
    m = round((a + b) / 2, 6)
    if m >= 0.209 and a > 0.190 and b > 0.190:
        return "PROMISING"
    if m < 0.195:
        return "DROP"
    return "AMBIGUOUS"


def main() -> None:
    rows = list(csv.DictReader(open(OUT / "scores.csv"))) if (OUT / "scores.csv").exists() else []
    last = {(r["variant"], r["seed"]): r for r in rows}  # later rows win
    jobs = list(csv.DictReader(open(OUT / "jobs.tsv"), delimiter="\t"))
    L = [f"# WEEK1 summary (Xu2025 subject-held-out, full test)", "",
         f"Written {dt.datetime.now().isoformat(timespec='seconds')} by the SUMMARY job. "
         "Metric: full-test `top5_acc_subject-agg` from saved predictions (tools/ensemble_eval.py, one run per call). "
         "Rule: PROMISING if 2-seed mean >= 0.209 and each seed > 0.190; DROP if mean < 0.195; else AMBIGUOUS. "
         "INCOMPLETE = a seed is not `ok` (rule not applied). Two seeds only: this is a screen, not a result.", "",
         "## Baseline: SHO-H (reve_harness)", "",
         "| run | s33 | s34 | s36 | mean (3) | sd | mean (s33,s34) |", "|---|---|---|---|---|---|---|",
         f"| SHO-H registry | 0.1988 | 0.1800 | 0.1875 | 0.1888 | 0.0095 | {(BASE['33'] + BASE['34']) / 2:.4f} |"]
    ctl = [last.get(("SHO-H", s)) for s in ("33", "34")]
    ctl_txt = " / ".join(f"s{s} {float(r['full_subj_agg']):.4f} ({r['status']})" if r and r['full_subj_agg'] else
                         f"s{s} ({r['status']})" if r else f"s{s} NOT SCORED"
                         for s, r in zip(("33", "34"), ctl))
    L += ["", f"Control re-score at the start of the chain: {ctl_txt}. "
          + ("Reproduced; scorer is trusted." if all(r and r["status"] == "ok" for r in ctl)
             else "**NOT reproduced: treat every number below as suspect.**"), ""]

    gate = {}  # tag -> (verdict, 2-seed mean or None); feeds the machine-readable GATE/BEST lines
    L += ["## Variants", "", "| variant | change | s33 | s34 | 2-seed mean | Δ vs SHO-H s33/s34 mean | verdict |",
          "|---|---|---|---|---|---|---|"]
    for tag, change in VARIANTS:
        r = [last.get((tag, s)) for s in ("33", "34")]
        cells = [f"{float(x['full_subj_agg']):.4f}" if x and x["status"] == "ok" else (x["status"] if x else "not scored")
                 for x in r]
        if all(x and x["status"] == "ok" for x in r):
            a, b = (float(x["full_subj_agg"]) for x in r)
            m = (a + b) / 2
            L.append(f"| {tag} | {change} | {cells[0]} | {cells[1]} | {m:.4f} | {m - (BASE['33'] + BASE['34']) / 2:+.4f} | **{verdict(a, b)}** |")
            gate[tag] = (verdict(a, b), m)
        else:
            L.append(f"| {tag} | {change} | {cells[0]} | {cells[1]} | — | — | **INCOMPLETE** |")
            gate[tag] = ("INCOMPLETE", None)
    L.append(f"| SHO-H | (baseline) | 0.1988 | 0.1800 | 0.1894 | 0 | — |")

    L += ["", "## Single-trial (top5@250, full test)", "", "| variant | s33 | s34 |", "|---|---|---|",
          "| SHO-H | 0.0705 | 0.0692 |"]
    for tag, _ in VARIANTS:
        r = [last.get((tag, s)) for s in ("33", "34")]
        L.append(f"| {tag} | " + " | ".join(f"{float(x['single_trial']):.4f}" if x and x["status"] == "ok" else "—" for x in r) + " |")

    L += ["", "## Every job", "",
          "| job | role | variant | seed | sacct state | elapsed | GPU | post-run check | refusals | OOM | score status | intended key in uid config |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for j in jobs:
        acct = subprocess.run(["sacct", "-j", j["job"], "-X", "-n", "-P", "-o", "State,Elapsed"],
                              capture_output=True, text=True).stdout.strip().splitlines()
        st, el = (acct[0].split("|") + ["", ""])[:2] if acct else ("<no sacct>", "")
        s = last.get((j["variant"], j["seed"])) if j["role"] in ("train", "control") else None
        if j["role"] == "train":
            L.append(f"| {j['job']} | train | {j['variant']} | {j['seed']} | {st} | {el} | {s['gpu'] if s else ''} | "
                     f"{s['post_run_check'] if s else '<not scored>'} | {s['refusals'] if s else ''} | {s['oom'] if s else ''} | "
                     f"{s['status'] if s else ''} | {s['intended_key'] if s else ''} |")
        else:
            L.append(f"| {j['job']} | {j['role']} | {j['variant']} | {j['seed']} | {st} | {el} |  |  |  |  | "
                     f"{s['status'] if s else ''} |  |")
    bad = [r for r in rows if r.get("post_run_check") not in ("", "0")]
    L += ["", "Post-run config check must be `0` for every training job. "
          + ("All training jobs that logged it report 0." if not bad else
             "**Non-zero or absent for: " + ", ".join(f"{r['variant']}-s{r['seed']} ({r['post_run_check']})" for r in bad)
             + ". Inspect defaults/config.yaml before any further run.**"),
          "", "Logs: `logs/nb_<job>.log` (training), `logs/nbcpu_<job>.log` (scoring/summary), "
          "`results/week1/csv/<variant>-s<seed>.{csv,log}` (ensemble_eval output). Raw rows: `results/week1/scores.csv`."]
    # Machine-readable gate lines, read by slurm/week1_gated_*.sbatch (grep -x). Added 2026-10-16.
    promising = {t: m for t, (v, m) in gate.items() if v == "PROMISING"}
    best = max(promising, key=promising.get) if promising else "none"
    L += ["", "## Machine-readable gate lines", "", "```"]
    L += [f"GATE {t} {gate.get(t, ('INCOMPLETE', None))[0]}" for t, _ in VARIANTS]
    L += [f"BEST {best}", "```"]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
