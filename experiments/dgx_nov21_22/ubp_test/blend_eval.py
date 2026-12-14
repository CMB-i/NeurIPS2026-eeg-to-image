# blend_eval.py: per-window L2-normalised prediction blends, px_eval protocol ('window' mode: normalise each window,
# sum per (subject, image), normalise, 200-way, 800 queries), SHARP gallery looked up by image id.
# Fixed weights only. Paired bootstrap (2000) over queries vs the sealedA s33 baseline alone.
import glob, json, os
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
D = "/dgxa_home/se24ucse119/lg_eval/preds"
S = "/dgxa_home/se24ucse119/neuralbench_storage/save/neuralbench.main.Experiment.run,1/"
RUNS = {"s33": f"{D}/sealedA_s33_uid/test_predictions", "s34": f"{D}/sealedA_s34_uid/test_predictions",
        "ubp51": glob.glob(S + "*c0ac2c2a/test_predictions")[0]}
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
    return np.concatenate([it[k] for k in ks]), pd.read_csv(glob.glob(f"{d}/data/metadata-*.csv")[0])

C = glob.glob("/dgxa_home/se24ucse119/neuralbench_storage/cache/neuralset.extractors.image.HuggingFaceImage._get_data,v6/*707b728a")[0]
E = {json.loads(l)["#key"]: json.loads(l) for f in glob.glob(C + "/*info.jsonl") for l in open(f) if "dtype" in l}
def cached(k):
    e = E[k]; return np.array(np.memmap(os.path.join(C, e["filename"]), dtype=e["dtype"], mode="r", offset=e["offset"], shape=tuple(e["shape"])))
gn = torch.tensor(nrm(np.stack([cached(f"Xu2025Alljoined/download/stimuli/images/{i:05d}.jpg") for i in range(16540, 16740)])).astype(np.float32), device=dev)

P, META = {}, None
COLS = ["timeline", "batch_idx", "subject_id", "group"]
for n, d in RUNS.items():
    p, m = load(d)
    if META is None: META = m
    same = m[COLS].reset_index(drop=True).equals(META[COLS].reset_index(drop=True))
    print(f"{n}: windows {len(p)} | window metadata identical to s33 (timeline, batch_idx, subject_id, group, order): {same}")
    assert same, f"{n}: window order differs - per-window blending would be misaligned"
    P[n] = F.normalize(torch.tensor(p.astype(np.float32), device=dev), dim=-1)
img = META["group"].map(lambda s: int(os.path.basename(s).split(".")[0])).to_numpy() - 16540
u, inv = np.unique(META["subject_id"].to_numpy().astype(np.int64) * 1000 + img, return_inverse=True)
inv_t = torch.tensor(inv, device=dev); tg = torch.tensor(u % 1000, device=dev); ar = torch.arange(len(u), device=dev)
def ranks(X):  # X: per-window vectors (already blended); px_eval window mode re-normalises each window
    X = F.normalize(X, dim=-1)
    Q = F.normalize(torch.zeros(len(u), X.shape[1], device=dev).index_add_(0, inv_t, X), dim=-1)
    Sc = Q @ gn.T
    return (Sc > Sc[ar, tg][:, None]).sum(1).cpu().numpy()

r0 = ranks(P["s33"])
print(f"queries {len(u)} | baseline s33 alone: top1 {(r0 < 1).mean():.4f} top5 {(r0 < 5).mean():.4f}")
idx = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
print(f"\n{'variant':<28} {'top1':>7} {'d top1 [95% CI]':>28} {'top5':>7} {'d top5 [95% CI]':>28}")
variants = [(f"w={w} s33 + {1 - w:.2f} ubp51", w * P["s33"] + (1 - w) * P["ubp51"]) for w in (0.5, 0.7, 0.85)]
variants += [("ubp51 alone", P["ubp51"]), ("control: 0.5 s33 + 0.5 s34", 0.5 * P["s33"] + 0.5 * P["s34"])]
for name, X in variants:
    r = ranks(X); row = f"{name:<28}"
    for k in (1, 5):
        d = (r < k) * 1.0 - (r0 < k) * 1.0; bs = d[idx].mean(1)
        row += f" {(r < k).mean():>7.4f} {d.mean():>+9.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
    print(row, flush=True)
