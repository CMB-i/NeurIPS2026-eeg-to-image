# auxc_eval.py: px_eval protocol ('window' mode, aggregate per (subject, image), 200-way SHARP gallery looked up
# by image id, 800 queries), AUX-CONCEPT candidates vs their matched SHO-H baselines, paired bootstrap (2000).
import glob, json, os
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
S = "/dgxa_home/se24ucse119/neuralbench_storage/save/neuralbench.main.Experiment.run,1/"
tp = lambda u: glob.glob(S + f"*{u}/test_predictions")[0]
PAIRS = [("s34", "92d453f4", "2be0ffff"), ("s36", "9273d9ee", "3778e296")]  # (seed, baseline uid, candidate uid)
dev = "cuda" if torch.cuda.is_available() else "cpu"
nrm = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
def items(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*info.jsonl")):
        for l in open(f):
            e = json.loads(l); fn = os.path.join(d, e.get("filename", ""))
            if "dtype" in e and os.path.isfile(fn):
                out[e["#key"]] = np.array(np.memmap(fn, dtype=e["dtype"], mode="r", offset=e["offset"], shape=tuple(e["shape"])))
    return out
def load(d):
    it = items(d); ks = sorted(k for k in it if k.startswith("y_pred"))
    P = np.concatenate([it[k] for k in ks]); T = np.concatenate([it["y_true_" + k.split("_")[-1]] for k in ks])
    return P, T, pd.read_csv(glob.glob(f"{d}/data/metadata-*.csv")[0])
C = glob.glob("/dgxa_home/se24ucse119/neuralbench_storage/cache/neuralset.extractors.image.HuggingFaceImage._get_data,v6/*707b728a")[0]
E = {json.loads(l)["#key"]: json.loads(l) for f in glob.glob(C + "/*info.jsonl") for l in open(f) if "dtype" in l}
def cached(k):
    e = E[k]; return np.array(np.memmap(os.path.join(C, e["filename"]), dtype=e["dtype"], mode="r", offset=e["offset"], shape=tuple(e["shape"])))
Gs = np.stack([cached(f"Xu2025Alljoined/download/stimuli/images/{i:05d}.jpg") for i in range(16540, 16740)])
gn = torch.tensor(nrm(Gs).astype(np.float32), device=dev)
def score(u):
    P, Y, M = load(tp(u))
    img = M["group"].map(lambda p: int(os.path.basename(p).split(".")[0])).to_numpy() - 16540
    assert img.min() >= 0 and img.max() < 200
    ytrue_ok = float(np.abs(Y - Gs[img]).max())
    keys, inv = np.unique(M["subject_id"].to_numpy().astype(np.int64) * 1000 + img, return_inverse=True)
    X = F.normalize(torch.tensor(P.astype(np.float32), device=dev), dim=-1)
    Q = F.normalize(torch.zeros(len(keys), X.shape[1], device=dev).index_add_(0, torch.tensor(inv, device=dev), X), dim=-1)
    Sc = Q @ gn.T; tg = torch.tensor(keys % 1000, device=dev)
    r = (Sc > Sc[torch.arange(len(keys), device=dev), tg][:, None]).sum(1).cpu().numpy()
    return keys, r, len(P), ytrue_ok, M[["timeline", "batch_idx", "subject_id", "group"]]
for seed, ub, uc in PAIRS:
    kb, rb, nb, yb, mb = score(ub); kc, rc, nc, yc, mc = score(uc)
    assert np.array_equal(kb, kc), "query sets differ"
    print(f"\n== {seed}: baseline ...{ub} vs AUX-CONCEPT ...{uc} | windows {nb} / {nc} | same window order: {mb.reset_index(drop=True).equals(mc.reset_index(drop=True))} "
          f"| y_true == sharp gallery max|diff| {yb:.1e} / {yc:.1e} | queries {len(kb)}")
    idx = np.random.default_rng(0).integers(0, len(kb), (2000, len(kb)))
    for nm, k in (("top1", 1), ("top5", 5)):
        a, z = (rb < k) * 1.0, (rc < k) * 1.0; d = z - a; bs = d[idx].mean(1)
        print(f"   {nm}: baseline {a.mean():.4f} | aux {z.mean():.4f} | diff {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
