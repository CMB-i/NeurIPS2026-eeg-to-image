"""UBP-1 Step 1: DINOv2-giant features of fovea-blurred (g=3) images, ksize224 in {45, 51}, for all
16,740 Alljoined images (16,540 train = bank order of ~/smooth_test/bank.npy, then the 200 test images).
Uses the experiment's own target extractor config (sealed_a, seed 33) + blur fields, so the features land in
the NeuralBench cache exactly where a training run with those fields will read them."""
import sys, time, glob, json, os
import numpy as np, torch
sys.path.insert(0, "/dgxa_home/se24ucse119/aux_concept")
from nbcfg import build_conf
from neuralbench.main import Experiment
from neuralset.events import etypes
import neuralset.extractors.image as im
assert hasattr(im, "_UbpBlur"), "UBP-1 patch not installed"

OUT = "/dgxa_home/se24ucse119/ubp_test"
IMG = "/dgxa_home/se24ucse119/neuralbench_storage/data/Xu2025Alljoined/download/stimuli/images/"
keys = [l.strip() for l in open("/dgxa_home/se24ucse119/smooth_test/bank_keys.txt") if l.strip()]
assert len(keys) == 16540 and all(k.endswith(f"{i:05d}.jpg") for i, k in enumerate(keys))
ids = list(range(16740))
events = [etypes.Image(filepath=IMG + f"{i:05d}.jpg", start=0.0, duration=0.1, timeline="ubp1",
                       extra={"study": "Xu2025Alljoined"}) for i in ids]
assert str(events[0].study_relative_path()) == keys[0]

base = Experiment(**build_conf(33, "reve_harness_sealed_a", dataset=None)).data.target
print("sharp target folder:", base.infra.uid(), "| cache root:", base.infra.folder, flush=True)
sharp_bank = np.load("/dgxa_home/se24ucse119/smooth_test/bank.npy")
nrm = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)

# sharp test-image features from the existing cache (read-only)
C = glob.glob(f"{base.infra.folder}/neuralset.extractors.image.HuggingFaceImage._get_data,v6/*707b728a")[0]
E = {}
for f in glob.glob(C + "/*info.jsonl"):
    for l in open(f):
        e = json.loads(l)
        if "dtype" in e: E[e["#key"]] = e
def cached(k):
    e = E[k]; return np.array(np.memmap(os.path.join(C, e["filename"]), dtype=e["dtype"], mode="r", offset=e["offset"], shape=tuple(e["shape"])))
sharp_test = np.stack([cached(f"Xu2025Alljoined/download/stimuli/images/{i:05d}.jpg") for i in range(16540, 16740)])

# sharp reproducibility: recompute 16 sharp images through the same extractor (no cache) and compare
import torch
from torchvision import transforms
from PIL import Image as _I
_tr = transforms.Compose([transforms.Resize(base.imsize), transforms.ToTensor()])
_x = torch.stack([_tr(_I.open(IMG + f"{i:05d}.jpg").convert("RGB")) for i in range(16)])
_t51 = type(base)(**{**base.model_dump(exclude_defaults=True), "blur_ksize224": 51, "blur_fovea_g": 3.0})
_x = _x.to(_t51.model_device)
with torch.no_grad():
    _lat = _t51._extract_batched_latents(_x)
_rec = np.stack([_t51._aggregate_layers(_t51._aggregate_tokens(l)).cpu().numpy() for l in _lat])
del _lat
_d = np.abs(_rec - sharp_bank[:16]).max(); _c = (nrm(_rec.astype(np.float64)) * nrm(sharp_bank[:16].astype(np.float64))).sum(1).min()
print(f"sharp recompute vs cache (16 imgs): max|diff| {_d:.2e}, min cos {_c:.8f}", flush=True)

# blur preview for a visual check
from PIL import Image
im0 = Image.open(IMG + "00000.jpg").convert("RGB")
for k in (45, 51):
    im._UbpBlur(k, 3.0)(im0).save(f"{OUT}/preview/00000_fovea_k{k}.png")

feats = {}
# sharp reproducibility check (16 images) before any blurred extraction
import gc
for k in (51, 45):
    if k == 51:
        t = _t51
    else:
        del t, _t51; gc.collect(); torch.cuda.empty_cache()
        t = type(base)(**{**base.model_dump(exclude_defaults=True), "blur_ksize224": k, "blur_fovea_g": 3.0})
    print(f"\n[k={k}] target folder: {t.infra.uid()}", flush=True)
    t0 = time.time()
    X = np.stack([np.asarray(x, np.float32) for x in t._get_data(events)])
    print(f"[k={k}] features {X.shape} {X.dtype} finite={np.isfinite(X).all()} in {time.time() - t0:.0f}s", flush=True)
    np.save(f"{OUT}/bank_blur_k{k}.npy", X[:16540]); np.save(f"{OUT}/test_blur_k{k}.npy", X[16540:])
    feats[k] = X
    bb, bt = nrm(X[:16540].astype(np.float64)), nrm(X[16540:].astype(np.float64))
    sb, st = nrm(sharp_bank.astype(np.float64)), nrm(sharp_test.astype(np.float64))
    c_tr, c_te = (bb * sb).sum(1), (bt * st).sum(1)
    print(f"[k={k}] train cos(blur,sharp) mean {c_tr.mean():.4f} min {c_tr.min():.4f} (id {c_tr.argmin():05d}) | test mean {c_te.mean():.4f} min {c_te.min():.4f}", flush=True)
    S = torch.tensor(bb, dtype=torch.float32) @ torch.tensor(sb, dtype=torch.float32).T
    top = S.topk(5, dim=1).indices.numpy(); gt = np.arange(16540)[:, None]
    print(f"[k={k}] blurred->sharp retrieval over 16,540 bank: top1 {(top[:, :1] == gt).any(1).mean():.4f} top5 {(top == gt).any(1).mean():.4f}", flush=True)

ks = sorted(feats)
print("\n=== sanity (cosine blurred vs sharp, per image) ===")
sb, st = nrm(sharp_bank.astype(np.float64)), nrm(sharp_test.astype(np.float64))
for k in ks:
    bb, bt = nrm(feats[k][:16540].astype(np.float64)), nrm(feats[k][16540:].astype(np.float64))
    c_tr, c_te = (bb * sb).sum(1), (bt * st).sum(1)
    print(f"k={k}: train cos mean {c_tr.mean():.4f} min {c_tr.min():.4f} (id {c_tr.argmin():05d}) p5 {np.percentile(c_tr, 5):.4f} | "
          f"test cos mean {c_te.mean():.4f} min {c_te.min():.4f}")
    S = torch.tensor(bb, dtype=torch.float32) @ torch.tensor(sb, dtype=torch.float32).T  # blurred -> sharp bank
    top = S.topk(5, dim=1).indices.numpy(); gt = np.arange(16540)[:, None]
    print(f"k={k}: blurred->sharp retrieval over 16,540 bank: top1 {(top[:, :1] == gt).any(1).mean():.4f} top5 {(top == gt).any(1).mean():.4f} | "
          f"same-concept top1 {((top[:, 0] // 10) == np.arange(16540) // 10).mean():.4f}")
    St = torch.tensor(bt, dtype=torch.float32) @ torch.tensor(st, dtype=torch.float32).T
    print(f"k={k}: blurred->sharp retrieval over 200 test: top1 {(St.argmax(1).numpy() == np.arange(200)).mean():.4f}")
    off = (sb @ sb[:2000].T)[np.arange(2000), :]  # reference: sharp-sharp cos of different images
print(f"reference: mean cos between DIFFERENT sharp bank images {((sb[:2000] @ sb[:2000].T).sum() - 2000) / (2000 * 1999):.4f}")
c12 = (nrm(feats[45].astype(np.float64)) * nrm(feats[51].astype(np.float64))).sum(1)
print(f"k45 vs k51 cos: mean {c12.mean():.4f} min {c12.min():.4f}")
