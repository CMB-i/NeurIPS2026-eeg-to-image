# ubp_eval.py: px_eval protocol ('window' mode, aggregate per (subject, image), 200-way, top-5) for
# baseline (sealedA s33, the 0.3563 run) vs UBP-1 k51 (seed 33), against
#   (i)  SHARP gallery  = DINOv2-giant features of the 200 sharp test images (what a submission is scored on)
#   (ii) BLURRED gallery = k51 fovea-blurred features of the same 200 images (diagnostic)
# Each window's target is looked up by image id (metadata 'group' filepath), so both runs use the same gallery.
# Paired bootstrap over the (subject, image) queries common to both runs.
import glob, json, os, sys
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

D = "/dgxa_home/se24ucse119/lg_eval/preds"
S = "/dgxa_home/se24ucse119/neuralbench_storage/save/neuralbench.main.Experiment.run,1/"
RUNS = {"baseline_sealedA_s33": f"{D}/sealedA_s33_uid/test_predictions",
        "ubp51_s33": glob.glob(S + "*c0ac2c2a/test_predictions")[0]}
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

# galleries, indexed by test image id - 16540
C = glob.glob("/dgxa_home/se24ucse119/neuralbench_storage/cache/neuralset.extractors.image.HuggingFaceImage._get_data,v6/*707b728a")[0]
E = {json.loads(l)["#key"]: json.loads(l) for f in glob.glob(C + "/*info.jsonl") for l in open(f) if "dtype" in l}
def cached(k):
    e = E[k]; return np.array(np.memmap(os.path.join(C, e["filename"]), dtype=e["dtype"], mode="r", offset=e["offset"], shape=tuple(e["shape"])))
G = {"sharp": np.stack([cached(f"Xu2025Alljoined/download/stimuli/images/{i:05d}.jpg") for i in range(16540, 16740)]),
     "blurred_k51": np.load("/dgxa_home/se24ucse119/ubp_test/test_blur_k51.npy")}
GT = {g: torch.tensor(nrm(v).astype(np.float32), device=dev) for g, v in G.items()}

res = {}
for name, d in RUNS.items():
    P, Y, M = load(d)
    col = next(c for c in ("subject_id", "subject") if c in M.columns)
    img = M["group"].map(lambda p: int(os.path.basename(p).split(".")[0])).to_numpy() - 16540
    assert img.min() >= 0 and img.max() < 200 and len(set(img)) == 200
    # which gallery this run's own saved y_true matches (consistency check)
    for g, v in G.items():
        print(f"{name}: saved y_true == {g} gallery (by image id): max|diff| {np.abs(Y - v[img]).max():.2e}")
    subj = M[col].to_numpy()
    key = pd.Series(list(zip(subj, img)))
    u, inv = np.unique(subj.astype(np.int64) * 1000 + img, return_inverse=True)
    X = F.normalize(torch.tensor(P.astype(np.float32), device=dev), dim=-1)                 # 'window' mode
    Q = F.normalize(torch.zeros(len(u), X.shape[1], device=dev).index_add_(0, torch.tensor(inv, device=dev), X), dim=-1)
    tg = torch.tensor(u % 1000, device=dev); ar = torch.arange(len(u), device=dev)
    res[name] = {"keys": u, "windows": len(P)}
    for g, Gn in GT.items():
        Sc = Q @ Gn.T
        res[name][g] = (Sc > Sc[ar, tg][:, None]).sum(1).cpu().numpy()
    print(f"{name}: windows {len(P)} | queries {len(u)} | top5 sharp {(res[name]['sharp'] < 5).mean():.4f} | "
          f"top5 blurred {(res[name]['blurred_k51'] < 5).mean():.4f} | top1 sharp {(res[name]['sharp'] < 1).mean():.4f}")

b, c = res["baseline_sealedA_s33"], res["ubp51_s33"]
assert np.array_equal(b["keys"], c["keys"]), "query sets differ"
n = len(b["keys"]); idx = np.random.default_rng(0).integers(0, n, (2000, n))
print(f"\npaired over {n} (subject, image) queries, 2000 bootstrap resamples")
print(f"{'gallery':>12} {'metric':>6} {'baseline':>9} {'ubp51':>9} {'diff':>8}  95% CI")
for g in ("sharp", "blurred_k51"):
    for nm, kk in (("top1", 1), ("top5", 5)):
        a, z = (b[g] < kk) * 1.0, (c[g] < kk) * 1.0
        d = z - a; bs = d[idx].mean(1)
        print(f"{g:>12} {nm:>6} {a.mean():>9.4f} {z.mean():>9.4f} {d.mean():>+8.4f}  [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
