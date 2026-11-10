"""WEEK1-EXT: write results/week1/SUMMARY_EXT.md (4-seed means of PROMISING variants vs SHO-H).

Reads SUMMARY.md (GATE/BEST lines; trusted only if newer than $GATE_AFTER, same rule as the gated jobs),
scores.csv (latest row per variant/seed) and jobs_ext.tsv. Always writes the file, also when nothing ran.
SHO-H full-test seeds with saved predictions: s33 0.1988, s34 0.1800, s36 0.1875 (s35 was never scored
on the full test set: no saved predictions), so the SHO-H reference is the 3-seed mean 0.1888.
"""
import csv
import datetime as dt
import os
import re
import statistics as st
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("WEEK1_OUT", REPO / "results/week1"))
SHOH = {"33": 0.19875, "34": 0.18, "36": 0.1875}  # results/ens2/shoH_3seeds_full.csv
TAGS = ["wd03", "bs128", "bs256"]


def main() -> None:
    summ = OUT / "SUMMARY.md"
    after = Path(os.environ.get("GATE_AFTER", ""))
    txt = summ.read_text() if summ.exists() else ""
    fresh = summ.exists() and after.is_file() and summ.stat().st_mtime > after.stat().st_mtime
    gate = {t: (re.findall(rf"^GATE {t} (\S+)$", txt, flags=re.M) or ["<missing>"])[-1] for t in TAGS}
    best = (re.findall(r"^BEST (\S+)$", txt, flags=re.M) or ["<missing>"])[-1]
    rows = list(csv.DictReader(open(OUT / "scores.csv"))) if (OUT / "scores.csv").exists() else []
    last = {(r["variant"], r["seed"]): r for r in rows}
    jobs = list(csv.DictReader(open(OUT / "jobs_ext.tsv"), delimiter="\t")) if (OUT / "jobs_ext.tsv").exists() else []

    m3 = st.mean(SHOH.values())
    L = ["# WEEK1-EXT summary", "",
         f"Written {dt.datetime.now().isoformat(timespec='seconds')}. SUMMARY.md "
         + (f"is fresh (newer than {after})." if fresh else
            f"is **missing or not newer than GATE_AFTER={after}**: no gate was open, nothing was trained."), "",
         "Gate lines read from SUMMARY.md: " + ", ".join(f"`GATE {t} {v}`" for t, v in gate.items()) + f", `BEST {best}`.", "",
         f"SHO-H reference (full test, saved predictions): s33 0.1988, s34 0.1800, s36 0.1875 → mean {m3:.4f}, "
         f"sd {st.stdev(SHOH.values()):.4f}. SHO-H s35 has no full-test score, so this is a 3-seed mean, not 4.", "",
         "## Promising variants, 4 seeds", "",
         "| variant | s33 | s34 | s35 | s36 | n ok | mean | sd | Δ vs SHO-H 3-seed mean | paired Δ on s33/s34/s36 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    any_p = False
    for t in TAGS:
        if not (fresh and gate[t] == "PROMISING"):
            continue
        any_p = True
        vals, cells = {}, []
        for s in ("33", "34", "35", "36"):
            r = last.get((t, s))
            if r and r["status"] == "ok":
                vals[s] = float(r["full_subj_agg"]); cells.append(f"{vals[s]:.4f}")
            else:
                cells.append(r["status"] if r else "not scored")
        n = len(vals)
        mean = st.mean(vals.values()) if vals else None
        sd = st.stdev(vals.values()) if n >= 2 else None
        paired = [vals[s] - SHOH[s] for s in ("33", "34", "36") if s in vals]
        L.append(f"| {t} | " + " | ".join(cells) + f" | {n} | " + (f"{mean:.4f}" if mean is not None else "—")
                 + " | " + (f"{sd:.4f}" if sd is not None else "—") + " | "
                 + (f"{mean - m3:+.4f}" if mean is not None else "—") + " | "
                 + (f"{st.mean(paired):+.4f} (n={len(paired)})" if paired else "—") + " |")
    if not any_p:
        L.append("| (none) | | | | | | | | | |")
    L += ["", "No new verdict rule is applied to 4 seeds. Read the mean against the SHO-H seed sd (~0.0095) "
          "and the paired Δ (same seeds, so the shared seed effects cancel).", "",
          "## Sealed candidate (job after this one)", "",
          (f"`BEST {best}` → the gated sealed job trains `reve_harness_sealed_{best}` (NB_SEED 33, no --dataset), "
           "unless its yaml is missing or differs from patches/." if fresh and best in TAGS else
           "No trusted BEST variant → the gated sealed job does not train."), "",
          "## Extension jobs", "", "| job | role | variant | seed | sacct state | elapsed | score status |", "|---|---|---|---|---|---|---|"]
    for j in jobs:
        acct = subprocess.run(["sacct", "-j", j["job"], "-X", "-n", "-P", "-o", "State,Elapsed"],
                              capture_output=True, text=True).stdout.strip().splitlines()
        sa, el = (acct[0].split("|") + ["", ""])[:2] if acct else ("<no sacct>", "")
        r = last.get((j["variant"], j["seed"])) if j["role"] == "gated-train" else None
        L.append(f"| {j['job']} | {j['role']} | {j['variant']} | {j['seed']} | {sa} | {el} | {r['status'] if r else ''} |")
    L += ["", "A gated job that did not train exits 0 quickly (sacct COMPLETED); its log `logs/nb_<id>.log` starts "
          "with `[week1-gate] … DECISION: …`. Training jobs end with `post-run config check: 0`."]
    (OUT / "SUMMARY_EXT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
