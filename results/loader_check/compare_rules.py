"""Upstream PR #276 rule vs our patch, per recording, on the raw EDF annotations (CPU, no signal load)."""
import os, sys, logging
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import pandas as pd
DATA = Path(os.environ.get("XU2025_PATH", Path.home() / "neuralbench_storage/data/Xu2025Alljoined"))
TEST_SUBJ = {9, 12, 15, 18}

def one(args):
    import mne
    from neuralfetch.studies.xu2025alljoined import Xu2025Alljoined
    mne.set_log_level("ERROR")
    s, ses, run = args
    fname = Xu2025Alljoined._get_fname(DATA, s, ses, run)
    raw = mne.io.read_raw(str(fname), preload=False, verbose="ERROR")
    base = raw.annotations.to_data_frame(time_format=None).rename(columns={"onset": "start"})
    # upstream (PR #276): right after the rename
    up = base.copy(); up = up[~up["start"].duplicated(keep=False)].reset_index(drop=True)
    up["duration"] = 0.1; up["type"] = "Image"
    # ours (installed patch): after duration/type are set
    ou = base.copy(); ou["duration"] = 0.1; ou["type"] = "Image"
    ou = ou[~ou.duplicated(subset=["start"], keep=False)].reset_index(drop=True)
    same = up.equals(ou[up.columns])
    lab = lambda d: d["description"].str.split(",", expand=True)[0]
    # what list_segments checks (stim rows only, no fix): the error's count
    st = base[lab(base).isin(["stim_train", "stim_test"])]
    seg_crit = int(st.duplicated(subset=["start"], keep=False).sum())
    r = {"subject": s, "session": ses, "run": run, "identical": same, "n_raw": len(base),
         "n_up": len(up), "n_ours": len(ou), "segmenter_criterion_rows": seg_crit}
    for name, d in (("up", up), ("ours", ou)):
        L = lab(d)
        for l in ("stim_train", "stim_test"):
            r[f"{name}_{l}"] = int((L == l).sum())
    return r

if __name__ == "__main__":
    logging.disable(logging.WARNING)
    rows = list(ProcessPoolExecutor(6).map(one, product(range(1, 21), range(1, 5), range(1, 20)), chunksize=8))
    df = pd.DataFrame(rows)
    df.to_csv(sys.argv[1], index=False)
    print("recordings:", len(df), "| identical kept-event tables (upstream vs ours):", int(df.identical.sum()), "/", len(df))
    print("raw rows", df.n_raw.sum(), "| kept upstream", df.n_up.sum(), "| kept ours", df.n_ours.sum(),
          "| dropped", df.n_raw.sum() - df.n_up.sum(), "| recordings with drops", int((df.n_raw != df.n_up).sum()))
    print("segmenter-criterion colliding rows (stim only, no fix):", df.segmenter_criterion_rows.sum(),
          "in", int((df.segmenter_criterion_rows > 0).sum()), "recordings")
    for l in ("stim_train", "stim_test"):
        print(f"{l}: upstream {df[f'up_{l}'].sum()}  ours {df[f'ours_{l}'].sum()}")
    t = df[df.subject.isin(TEST_SUBJ)]
    print("stim_test of subjects 9/12/15/18: upstream", t.up_stim_test.sum(), " ours", t.ours_stim_test.sum())
