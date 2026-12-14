# csls_eval.py: CSLS re-scoring diagnostic on the 200-way gallery (TRANSDUCTIVE: r_g uses all queries).
# Loaders and 'window'-mode aggregation copied from smooth_eval.py.
import json, glob, os, sys, numpy as np, pandas as pd, torch
import torch.nn.functional as F
D = sys.argv[1]; names = sys.argv[2:]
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
def skew(x):
    x = np.asarray(x, float); m = x.mean(); s = x.std()
    return float(((x - m) ** 3).mean() / s ** 3) if s > 0 else 0.0
def hub(S):  # per-gallery-item count of appearances in queries' top-5
    top = S.topk(5, dim=1).indices.cpu().numpy().ravel()
    c = np.bincount(top, minlength=S.shape[1]); return c, skew(c)

KS = (5, 10, 20, 50)
for name in names:
    P, Y, META = load(name)
    col = next(c for c in ("subject_id", "subject") if c in META.columns)
    subj = pd.factorize(META[col])[0]
    Gt, tidx = np.unique(Y, axis=0, return_inverse=True); tidx = tidx.ravel()
    gn = torch.tensor(nrm(Gt).astype(np.float32), device=dev)
    gid = subj * 100000 + tidx; u, inv = np.unique(gid, return_inverse=True)
    tg = np.zeros(len(u), int); tg[inv] = tidx
    inv_t = torch.tensor(inv, device=dev); tg_t = torch.tensor(tg, device=dev); ar = torch.arange(len(u), device=dev)
    X = F.normalize(torch.tensor(P.astype(np.float32), device=dev), dim=-1)            # 'window' mode
    M = torch.zeros(len(u), X.shape[1], device=dev).index_add_(0, inv_t, X)
    Q = F.normalize(M, dim=-1); S = Q @ gn.T                                           # [n_queries, 200]
    rk = lambda Sc: (Sc > Sc[ar, tg_t][:, None]).sum(1).cpu().numpy()
    r0 = rk(S); h0 = (r0 < 5) * 1.0
    rng = np.random.default_rng(0); idx = rng.integers(0, len(u), (1000, len(u)))
    c0, sk0 = hub(S)
    print(f"\n== {name} | queries {len(u)} | gallery {len(Gt)} | baseline top5 {h0.mean():.4f}")
    print(f"   baseline hubness: skew(times-in-top5) = {sk0:+.3f}  (max {c0.max()}, min {c0.min()}, "
          f"#never-in-top5 {(c0 == 0).sum()}, mean {c0.mean():.1f})")
    print(f"   {'k':>3} {'CSLS top5':>9} {'diff':>8}  95% CI              skew(CSLS)")
    for k in KS:
        rg = S.topk(k, dim=0).values.mean(0)                                            # [200], over all queries
        Sc = 2 * S - rg[None, :]
        r = rk(Sc); d = (r < 5) * 1.0 - h0; bs = d[idx].mean(1)
        _, sk = hub(Sc)
        print(f"   {k:>3} {(r < 5).mean():>9.4f} {d.mean():>+8.4f}  [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]   {sk:+.3f}", flush=True)
