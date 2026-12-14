# hub_fix.py: deployable linear hubness correction p' = p - alpha*|p|*w_hat, cross-fit by subject.
# Fit (half A): Q_A = aggregated unit-norm queries ('window' mode, as csls_eval.py) of A's subjects;
#   r_b = mean top-10 cos(b, Q_A) for each of the 16,540 bank (training-image) embeddings; ridge r_b ~ b.w
#   (intercept, lambda by 5-fold CV on the bank). w_hat = w/|w|. Nominal alpha = |w|/2 from the CSLS algebra
#   (2 q.g - (c + g.w) ranks like g.(q - w/2)), computed on A only.
# Eval (half B): 200-way gallery and 16,740-way gallery (200 test images + 16,540 bank images).
# NOTE: Q_A are predictions on the TEST split (other subjects, same 200 test images; no labels used).
import json, glob, os, sys, numpy as np, pandas as pd, torch
import torch.nn.functional as F
D, BANK = sys.argv[1], sys.argv[2]; names = sys.argv[3:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
K, ALPHAS, NBOOT = 10, (0.25, 0.5, 1.0), 1000
LAMS = np.logspace(-3, 3, 13)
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

bank = torch.tensor(nrm(np.load(BANK).astype(np.float32)), device=dev)               # [16540, 1536]
B64 = bank.double()

def ridge_cv(y):
    """y [N] -> (w [F], best lambda, CV R^2, in-sample R^2). Intercept via centering."""
    N = len(y); perm = torch.randperm(N, generator=torch.Generator().manual_seed(0)).to(dev)
    folds = perm.chunk(5); r2 = np.zeros(len(LAMS))
    for f in folds:
        tr = torch.ones(N, dtype=torch.bool, device=dev); tr[f] = False
        X, t = B64[tr], y[tr]; mx, mt = X.mean(0), t.mean(); Xc, tc = X - mx, t - mt
        e, V = torch.linalg.eigh(Xc.T @ Xc); z = V.T @ (Xc.T @ tc)
        Xv, tv = B64[f] - mx, y[f]
        for j, lam in enumerate(LAMS):
            w = V @ (z / (e + lam)); pred = Xv @ w + mt
            r2[j] += 1 - ((tv - pred) ** 2).sum().item() / ((tv - tv.mean()) ** 2).sum().item()
    r2 /= 5; j = int(r2.argmax()); lam = LAMS[j]
    mx, mt = B64.mean(0), y.mean(); Xc, tc = B64 - mx, y - mt
    w = torch.linalg.solve(Xc.T @ Xc + lam * torch.eye(Xc.shape[1], device=dev, dtype=Xc.dtype), Xc.T @ tc)
    r2_in = 1 - ((tc - Xc @ w) ** 2).sum().item() / (tc ** 2).sum().item()
    return w.float(), lam, r2[j], r2_in

for name in names:
    P, Y, META = load(name)
    col = next(c for c in ("subject_id", "subject") if c in META.columns)
    subj_raw = META[col].to_numpy(); subj = pd.factorize(subj_raw)[0]
    Gt, tidx = np.unique(Y, axis=0, return_inverse=True); tidx = tidx.ravel()
    gn = torch.tensor(nrm(Gt).astype(np.float32), device=dev)
    G_large = torch.cat([gn, bank])                                                   # target rows = first 200
    gid = subj * 100000 + tidx; u, inv = np.unique(gid, return_inverse=True)
    tg = np.zeros(len(u), int); tg[inv] = tidx
    qsubj = np.zeros(len(u), subj_raw.dtype); qsubj[inv] = subj_raw                   # subject of each query
    inv_t = torch.tensor(inv, device=dev); tg_t = torch.tensor(tg, device=dev)
    Pt = torch.tensor(P.astype(np.float32), device=dev); pnorm = Pt.norm(dim=-1, keepdim=True)

    def queries(Pw):  # 'window' mode aggregation, unit-norm [n_queries, F]
        X = F.normalize(Pw, dim=-1)
        return F.normalize(torch.zeros(len(u), X.shape[1], device=dev).index_add_(0, inv_t, X), dim=-1)
    def ranks(Q, G, sel):
        S = Q[sel] @ G.T; t = tg_t[sel]
        return (S > S[torch.arange(len(t), device=dev), t][:, None]).sum(1).cpu().numpy()

    Q0 = queries(Pt)
    full = (ranks(Q0, gn, torch.arange(len(u), device=dev)) < 5).mean()
    subs = sorted(set(qsubj.tolist()))
    halves = [subs[: len(subs) // 2], subs[len(subs) // 2:]]
    print(f"\n==== {name} | windows {len(P)} | queries {len(u)} | subjects {subs} | full-set baseline top5 (200-way) {full:.4f}")
    for a, b in ((0, 1), (1, 0)):
        fitA, evB = halves[a], halves[b]
        mA = torch.tensor(np.isin(qsubj, fitA), device=dev); mB = torch.tensor(np.isin(qsubj, evB), device=dev)
        QA = Q0[mA]
        r = (bank @ QA.T).topk(K, dim=1).values.mean(1).double()                      # [16540]
        w, lam, r2cv, r2in = ridge_cv(r)
        wn = w.norm().item(); w_hat = w / w.norm(); a_nom = wn / 2
        cos_bm = F.cosine_similarity(w_hat, bank.mean(0), dim=0).item()
        cos_qm = F.cosine_similarity(w_hat, QA.mean(0), dim=0).item()
        print(f"\n  fit subjects {fitA} ({int(mA.sum())} queries) -> eval subjects {evB} ({int(mB.sum())} queries)")
        print(f"  r_b: mean {r.mean().item():.4f} sd {r.std().item():.4f} | ridge lambda {lam:g}  CV R^2 {r2cv:.3f}  in-sample R^2 {r2in:.3f}"
              f" | |w| {wn:.3f} -> nominal alpha {a_nom:.3f} | cos(w_hat, bank mean) {cos_bm:+.3f}  cos(w_hat, Q_A mean) {cos_qm:+.3f}")
        selB = torch.nonzero(mB).ravel(); nB = len(selB)
        idx = np.random.default_rng(0).integers(0, nB, (NBOOT, nB))
        base = {g: ranks(Q0, G, selB) for g, G in (("200", gn), ("16740", G_large))}
        print(f"  {'gallery':>7} {'alpha':>11} {'base top5':>9} {'corr top5':>9} {'diff':>8}  95% CI")
        for al in ALPHAS + (a_nom,):
            Qc = queries(Pt - al * pnorm * w_hat[None, :])
            tag = f"{al:.3f}" + ("(nom)" if al == a_nom else "     ")
            for g, G in (("200", gn), ("16740", G_large)):
                rc = ranks(Qc, G, selB); d = (rc < 5) * 1.0 - (base[g] < 5) * 1.0; bs = d[idx].mean(1)
                print(f"  {g:>7} {tag:>11} {(base[g] < 5).mean():>9.4f} {(rc < 5).mean():>9.4f} {d.mean():>+8.4f}  "
                      f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]", flush=True)
