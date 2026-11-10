"""Part B: does L2-normalising embeddings before the subject-level average change full-test scores?
One run per invocation. Reuses tools/ensemble_eval.py's loaders and NeuralBench's metric code.

    python results/norm_check/norm_eval.py NAME UID_FOLDER EXPECT_SUBJ EXPECT_SINGLE

Variants (full test set, all 64,754 segments):
  raw        ensemble_eval's path unchanged (control; must equal the logged CSV values exactly)
  l2n        each embedding L2-normalised, then _get_test_full_metrics (mean within subject x image)
  l2n+renorm l2n, agg_retrieval_preds (same mean), L2-normalise the aggregates, then the metric
             (manual replication of _get_test_full_metrics' subject-agg branch, checked against l2n)
"""
import os, sys, json
os.environ.setdefault("TQDM_DISABLE", "1")
from pathlib import Path
import logging, warnings
import numpy as np, pandas as pd, pydantic, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import ensemble_eval as ee  # noqa: E402  (open_run, read_array, l2n, KEEP, PREFIX)
from neuralbench.callbacks import TestFullRetrievalMetrics, WindowPredictionCollector
from neuralbench.defaults.metrics import test_full_retrieval_metrics
from neuraltrain.metrics import BaseMetric
from neuraltrain.metrics.utils import agg_per_group, agg_retrieval_preds

torch.set_num_threads(8)
logging.disable(logging.WARNING)
warnings.filterwarnings("ignore")
name, folder, exp_subj, exp_single = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])

cache, keys, meta = ee.open_run(folder)
n = len(meta)
y_true = ee.read_array(cache, keys, WindowPredictionCollector._Y_TRUE_PREFIX, n)
y = ee.read_array(cache, keys, WindowPredictionCollector._Y_PRED_PREFIX, n)
del cache
groups = meta["group"].astype(str).tolist()
subjects = meta["subject_id"].tolist()
configs = pydantic.TypeAdapter(list[BaseMetric]).validate_python(test_full_retrieval_metrics)
metrics = {ee.PREFIX + m.log_name: m.build() for m in configs if m.log_name in ee.KEEP}
yt = torch.from_numpy(y_true)
SUBJ, SUBJ1 = ee.PREFIX + "top5_acc_subject-agg", ee.PREFIX + "top1_acc_subject-agg"
SINGLE, SINGLE1 = ee.PREFIX + "top5_acc_size=250", ee.PREFIX + "top1_acc_size=250"

def nb(x):
    res = {}
    for size in (None, 250):
        with torch.no_grad():
            out = TestFullRetrievalMetrics._get_test_full_metrics(
                y_pred=torch.from_numpy(np.ascontiguousarray(x)), y_true=yt, groups_pred=groups,
                subjects_pred=subjects, metrics=metrics, retrieval_set_size=size, step_name="test")
        res.update({k: float(v) for k, v in out.items()})
    return res

def manual_subj_agg(x, renorm):
    """_get_test_full_metrics subject-agg branch (retrieval_set_size None), optional renorm step."""
    agg_true, agg_groups_true = agg_per_group(yt, groups=groups, agg_func="mean")
    agg_pred, agg_groups_pred = agg_retrieval_preds(torch.from_numpy(x), groups_pred=groups,
                                                    subjects_pred=subjects)
    if renorm:
        agg_pred = agg_pred / (agg_pred.norm(dim=1, keepdim=True) + 1e-12)
    res = {}
    for k in (SUBJ, SUBJ1):
        m = metrics[k].to("cpu"); m.reset()
        m.update(agg_pred, agg_true, agg_groups_pred, agg_groups_true)
        res[k] = float(m.compute())
    return res, agg_pred

# norms
nrm = np.linalg.norm(y, axis=1)
by_subj = pd.Series(nrm).groupby(meta["subject_id"].to_numpy()).agg(["mean", "std"])
_, agg_raw = manual_subj_agg(y, renorm=False)
agg_nrm = agg_raw.norm(dim=1).numpy()
print(f"{name}: n={n}  ||e|| mean {nrm.mean():.4f} std {nrm.std():.4f} (cv {nrm.std()/nrm.mean():.3f}) "
      f"min {nrm.min():.4f} max {nrm.max():.4f}")
print("per subject_id ||e|| mean/std:\n" + by_subj.round(4).to_string())
print(f"subject x image raw-mean vectors: n={len(agg_nrm)}  norm mean {agg_nrm.mean():.4f} std {agg_nrm.std():.4f}"
      f"  (ratio to trial-norm mean {agg_nrm.mean()/nrm.mean():.3f})")
del agg_raw

rows = {}
r = nb(y)
rows["raw"] = r
ok = r[SUBJ] == exp_subj and r[SINGLE] == exp_single
print(f"CONTROL raw: subj-agg {r[SUBJ]!r} vs logged {exp_subj!r}; single@250 {r[SINGLE]!r} vs logged {exp_single!r} -> "
      f"{'EXACT MATCH' if ok else 'MISMATCH'}")
if not ok:
    sys.exit("control did not reproduce the logged numbers; stopping")
m_raw, _ = manual_subj_agg(y, renorm=False)
print(f"manual replication on raw: subj-agg {m_raw[SUBJ]!r} (function {r[SUBJ]!r})")
assert m_raw[SUBJ] == r[SUBJ] and m_raw[SUBJ1] == r[SUBJ1]

yn = ee.l2n(y); del y
rows["l2n"] = nb(yn)
m_l2n, _ = manual_subj_agg(yn, renorm=False)
assert m_l2n[SUBJ] == rows["l2n"][SUBJ], (m_l2n, rows["l2n"][SUBJ])
m_ren, _ = manual_subj_agg(yn, renorm=True)
single_ren = nb(ee.l2n(yn))  # per-trial: renorm of a unit vector; only its single-trial cols are used
rows["l2n+renorm"] = {SUBJ: m_ren[SUBJ], SUBJ1: m_ren[SUBJ1], SINGLE: single_ren[SINGLE], SINGLE1: single_ren[SINGLE1]}

print(f"\n{'variant':12s} {'subj-agg top5':>14s} {'subj-agg top1':>14s} {'single top5@250':>16s} {'single top1@250':>16s}")
for v, d in rows.items():
    print(f"{v:12s} {d[SUBJ]:14.4f} {d[SUBJ1]:14.4f} {d[SINGLE]:16.4f} {d[SINGLE1]:16.4f}")
print("exact values:", json.dumps({v: {k.split('/')[-1]: d[k] for k in (SUBJ, SUBJ1, SINGLE, SINGLE1)} for v, d in rows.items()}))
out = ROOT / "results/norm_check" / f"{name}.json"
out.write_text(json.dumps({"name": name, "folder": str(folder), "n": n,
    "norm_mean": float(nrm.mean()), "norm_std": float(nrm.std()),
    "agg_norm_mean": float(agg_nrm.mean()), "agg_norm_std": float(agg_nrm.std()),
    "by_subject": by_subj.to_dict(),
    "scores": {v: {k.split('/')[-1]: d[k] for k in (SUBJ, SUBJ1, SINGLE, SINGLE1)} for v, d in rows.items()}}, indent=1))
print(f"wrote {out}")
