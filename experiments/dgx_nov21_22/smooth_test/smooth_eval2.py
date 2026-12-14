# smooth_eval2.py: kNN smoothing with V1 (centered image bank) and V2 (centered concept-centroid bank).
# Loaders / ranks / bootstrap identical to smooth_eval.py. Leak assert uses the NON-centered bank.
import json, glob, os, sys, numpy as np, pandas as pd, torch
import torch.nn.functional as F
D, BANK, KEYS = sys.argv[1], sys.argv[2], sys.argv[3]; names = sys.argv[4:]
CH = int(os.environ.get("CHUNK", "1024"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
def nrm(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
def items(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*info.jsonl")):
        for l in open(f):
            e = json.loads(l); fn = os.path.join(d, e.get("filename", ""))
            if "dtype" in e and os.path.isfile(fn):
                out[e["#key"]] = np.array(np.memmap(fn, dtype=e["dtype"], mode="r", offset=e["offset"], shape=tuple(e["shape"])))
    return out
def load(name):
    it = items(f"{D}/{name}"); ks = sorted(k for k in it if k.startswith("y_pred"))
    P = np.concatenate([it[k] for k in ks]); T = np.concatenate([it["y_true_" + k.split("_")[-1]] for k in ks])
    return P, T, pd.read_csv(glob.glob(f"{D}/{name}/data/metadata-*.csv")[0])

raw = np.load(BANK).astype(np.float64)
ids = np.array([int(os.path.basename(l.strip()).split(".")[0]) for l in open(KEYS) if l.strip()])
assert len(ids) == len(raw) == 16540 and ids.max() < 16540
bank0 = torch.tensor(nrm(raw).astype(np.float32), device=dev)                      # leak check only
v1 = nrm(raw - raw.mean(0))                                                          # V1 centered image bank
cid = ids // 10; nc = cid.max() + 1
cen = np.zeros((nc, raw.shape[1])); np.add.at(cen, cid, raw); cnt = np.bincount(cid, minlength=nc)
assert nc == 1654 and (cnt == 10).all()
cen /= cnt[:, None]; v2 = nrm(cen - cen.mean(0))                                     # V2 concept centroids
BANKS = {"V1": torch.tensor(v1.astype(np.float32), device=dev), "V2": torch.tensor(v2.astype(np.float32), device=dev)}
print(f"banks: V1 {tuple(BANKS['V1'].shape)}  V2 {tuple(BANKS['V2'].shape)}  chunk {CH}  device {dev}")

def smooth(P, bank, k, tau, beta):
    if beta == 0: return P
    out = torch.empty_like(P)
    for s in range(0, len(P), CH):
        p = P[s:s+CH]; pn = F.normalize(p, dim=-1)
        v, i = (pn @ bank.T).topk(k, dim=-1)
        w = (v / tau).softmax(-1)
        nb = F.normalize((w.unsqueeze(-1) * bank[i]).sum(1), dim=-1)
        out[s:s+CH] = (1 - beta) * p + beta * p.norm(dim=-1, keepdim=True) * nb
    return out

GRID = [("base", 0, 0, 0)] + [("V1", k, 0.05, b) for k in (5, 20) for b in (0.05, 0.1, 0.25)] \
                           + [("V2", k, 0.05, b) for k in (3, 10) for b in (0.05, 0.1, 0.25)]
for name in names:
    P, Y, META = load(name)
    col = next(c for c in ("subject_id", "subject") if c in META.columns)
    subj = pd.factorize(META[col])[0]
    Gt, tidx = np.unique(Y, axis=0, return_inverse=True); tidx = tidx.ravel()
    gn = torch.tensor(nrm(Gt).astype(np.float32), device=dev)
    leak = (gn @ bank0.T).max().item()
    print(f"\n== {name} | gallery {len(Gt)} | max cos(test image, bank) = {leak:.4f}")
    assert leak < 0.999, "test images are in the bank - leak"
    gid = subj * 100000 + tidx; u, inv = np.unique(gid, return_inverse=True)
    tg = np.zeros(len(u), int); tg[inv] = tidx
    inv_t = torch.tensor(inv, device=dev); tg_t = torch.tensor(tg, device=dev); ar = torch.arange(len(u), device=dev)
    Pt = torch.tensor(P.astype(np.float32), device=dev)
    def ranks(Pw, mode):
        X = F.normalize(Pw, dim=-1) if mode == "window" else Pw
        M = torch.zeros(len(u), X.shape[1], device=dev).index_add_(0, inv_t, X)
        S = F.normalize(M, dim=-1) @ gn.T
        return (S > S[ar, tg_t][:, None]).sum(1).cpu().numpy()
    base = {m: ranks(Pt, m) for m in ("window", "raw")}
    rng = np.random.default_rng(0); idx = rng.integers(0, len(u), (1000, len(u)))
    print(f"{'bank':>4} {'k':>3} {'tau':>5} {'beta':>5} {'mode':>7} {'top5':>7} {'diff':>8}  95% CI")
    for bk, k, t, b in GRID:
        Ps = Pt if b == 0 else smooth(Pt, BANKS[bk], k, t, b)
        for m in ("window", "raw"):
            r = ranks(Ps, m); d = (r < 5) * 1.0 - (base[m] < 5) * 1.0; bs = d[idx].mean(1)
            print(f"{bk:>4} {k:>3} {t:>5} {b:>5} {m:>7} {(r<5).mean():>7.4f} {d.mean():>+8.4f}  [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]", flush=True)
