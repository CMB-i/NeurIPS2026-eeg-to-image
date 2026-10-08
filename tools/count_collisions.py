"""Count the Image annotations dropped by the local collision patch in the Xu2025 loader.

neuralfetch/studies/xu2025alljoined.py:194-195 (local addition, not upstream) drops every
annotation whose onset time ('start') is shared with another one in the same recording:

    events_df = events_df[~events_df.duplicated(subset=["start"], keep=False)]

The cached study events already have this applied, so this tool re-reads the raw EDF
annotations of every recording (same file lookup as the study: Xu2025Alljoined._get_fname over
subjects 1-20, sessions 1-4, blocks 1-19), applies the same steps as _load_timeline_events
(annotations -> data frame, rename onset -> start, the drop, label = description field 0) and
counts total / dropped / kept rows per recording, subject and label.

    python tools/count_collisions.py --out results/prep_sealed1/collisions.csv [--workers 6]

CPU only; reads EDF headers/annotations without loading the signal into memory.
"""

import argparse
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("XU2025_PATH", Path.home() / "neuralbench_storage/data/Xu2025Alljoined"))


def count_one(args: tuple[int, int, int]) -> dict:
    import mne
    from neuralfetch.studies.xu2025alljoined import Xu2025Alljoined

    mne.set_log_level("ERROR")
    subject, session, run = args
    fname = Xu2025Alljoined._get_fname(DATA, subject, session, run)
    raw = mne.io.read_raw(str(fname), preload=False, verbose="ERROR")
    df = raw.annotations.to_data_frame(time_format=None).rename(columns={"onset": "start"})
    dup = df.duplicated(subset=["start"], keep=False)
    label = df["description"].str.split(",", expand=True)[0]
    row = {"subject": subject, "session": session, "run": run, "file": fname.name,
           "rows_total": len(df), "rows_dropped": int(dup.sum()), "rows_kept": int((~dup).sum()),
           "n_collision_groups": int(df[dup].groupby("start").ngroups) if dup.any() else 0}
    for lab in ("stim_train", "stim_test"):
        m = label == lab
        row[f"{lab}_total"] = int(m.sum())
        row[f"{lab}_dropped"] = int((m & dup).sum())
    other = ~label.isin(["stim_train", "stim_test"])
    row["other_total"], row["other_dropped"] = int(other.sum()), int((other & dup).sum())
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    logging.disable(logging.WARNING)
    if not (DATA / "download" / "raw_eeg").is_dir():
        sys.exit(f"raw EDFs not found under {DATA}/download/raw_eeg (set XU2025_PATH)")

    jobs = list(product(range(1, 21), range(1, 5), range(1, 20)))
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(count_one, jobs, chunksize=8))
    df = pd.DataFrame(rows).sort_values(["subject", "session", "run"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    cols = ["rows_total", "rows_dropped", "rows_kept", "stim_train_total", "stim_train_dropped",
            "stim_test_total", "stim_test_dropped", "other_total", "other_dropped"]
    per_subj = df.groupby("subject")[cols].sum()
    per_subj["recordings"] = df.groupby("subject").size()
    per_subj["recordings_with_drops"] = df[df.rows_dropped > 0].groupby("subject").size()
    per_subj = per_subj.fillna(0).astype(int)
    per_subj["pct_dropped"] = (100 * per_subj.rows_dropped / per_subj.rows_total).round(3)
    tot = df[cols].sum()
    pd.set_option("display.width", 250)
    print(f"recordings read: {len(df)} (subjects 1-20 x sessions 1-4 x blocks 1-19)")
    print("\nper subject:")
    print(per_subj.to_string())
    print("\nper split (annotation label):")
    for lab in ("stim_train", "stim_test", "other"):
        t, d = int(tot[f"{lab}_total"]), int(tot[f"{lab}_dropped"])
        print(f"  {lab:10s} total {t:9d}  dropped {d:6d}  kept {t - d:9d}  ({100 * d / max(t, 1):.3f}%)")
    print(f"\nTOTAL rows {int(tot.rows_total)}  dropped {int(tot.rows_dropped)} "
          f"({100 * tot.rows_dropped / tot.rows_total:.3f}%)  kept {int(tot.rows_kept)}; "
          f"recordings with any drop: {int((df.rows_dropped > 0).sum())}/{len(df)}; "
          f"collision groups: {int(df.n_collision_groups.sum())}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
