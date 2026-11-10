"""REVE.from_pretrained(<name>) as NtReve calls it (n_chans 32, n_times 200, n_outputs 2): architecture,
weights == safetensors, peak/settled host RSS of the build, and activation bytes saved for backward at
B=4/8/16 through the harness preprocessing + mean + Linear(embed_dim, 1536). One model per process."""
import gc, resource, sys, time, logging, warnings
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(8)
name = sys.argv[1]
def rss_now():
    return int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) / 2**20
def rss_peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
from braindecode.models import REVE
r0 = rss_now(); t = time.time()
m = REVE.from_pretrained(name, n_chans=32, n_times=200, n_outputs=2)
gc.collect()
n = sum(p.numel() for p in m.parameters())
print(f"{name}: built in {time.time()-t:.1f}s | embed_dim {m.embed_dim} depth {m.depth} heads {m.heads} | params {n:,} ({n*4/2**30:.2f} GiB fp32)")
print(f"  host RSS: before {r0:.2f} GiB, peak during build {rss_peak():.2f} GiB, settled {rss_now():.2f} GiB")
# weights really loaded? compare every tensor present in the safetensors file
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
sd = load_file(hf_hub_download(name, "model.safetensors"))
msd = m.state_dict()
common = [k for k in sd if k in msd and sd[k].shape == msd[k].shape]
diff = max(float((sd[k].float() - msd[k].float()).abs().max()) for k in common)
print(f"  safetensors keys {len(sd)}, model keys {len(msd)}, matched {len(common)}, max|model - file| {diff}; "
      f"model keys not in file: {[k for k in msd if k not in sd][:6]}")
del sd; gc.collect()
head = nn.Linear(m.embed_dim, 1536)
def saved_bytes(B):
    seen = {}
    def pack(t):
        try: key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        except Exception: key = (id(t), t.numel() * t.element_size())
        seen[key] = key[1]; return t
    x = torch.randn(B, 32, 120)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        x = F.interpolate(x, size=200, mode="linear", align_corners=False)
        x = ((x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)).clamp(-15, 15)
        h = m(x, pos=torch.randn(B, 32, 3) * 0.05, return_output=True)[-1]
        y = head(h.mean(1)); (y ** 2).mean()
    return sum(seen.values()), tuple(y.shape)
s = {}
for B in (2, 4, 8, 16):
    s[B], shp = saved_bytes(B)
    print(f"  B={B}: output {shp}, saved activations {s[B]/2**30:.3f} GiB")
per = (s[16] - s[8]) / 8
fixed = (n + sum(p.numel() for p in head.parameters())) * 16
for B in (32, 64):
    act = s[16] + per * (B - 16)
    print(f"  EXTRAPOLATED B={B}: activations {act/2**30:.2f} GiB + params/grads/AdamW {fixed/2**30:.2f} GiB = {(act+fixed)/2**30:.2f} GiB (+ CUDA context ~0.5 GiB)")
print(f"  final host peak RSS {rss_peak():.2f} GiB")
