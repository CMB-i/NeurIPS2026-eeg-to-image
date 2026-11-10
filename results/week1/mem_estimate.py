"""CPU estimate of training memory vs batch size for the reve_harness model shape (32 ch, 120 -> 200
samples, REVE-base full fine-tune, mean over tokens, Linear 512 -> 1536). Counts bytes of tensors
autograd saves for backward (deduplicated by storage), at small batches; extrapolates linearly.
Random init (memory does not depend on weight values). Fixed cost = params + grads + AdamW 2 states."""
import torch, torch.nn as nn, torch.nn.functional as F, logging
logging.disable(logging.WARNING)
from braindecode.models import REVE
torch.manual_seed(0); torch.set_num_threads(8)
reve = REVE(n_chans=32, n_times=200, n_outputs=2); head = nn.Linear(512, 1536)
n_par = sum(p.numel() for p in reve.parameters()) + sum(p.numel() for p in head.parameters())
fixed = n_par * 4 * 4  # fp32 params + grads + exp_avg + exp_avg_sq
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
        pos = torch.randn(B, 32, 3) * 0.05
        h = reve(x, pos=pos, return_output=True)[-1]
        print(f"  B={B}: token output shape {tuple(h.shape)}")
        h = h.flatten(1, -2).mean(1) if h.ndim > 3 else h.mean(1)
        y = head(h); loss = (y ** 2).mean()
    return sum(seen.values())
print(f"params {n_par:,}; fixed (params+grads+AdamW) {fixed/2**30:.2f} GiB")
s = {B: saved_bytes(B) for B in (4, 8, 16)}
for B, v in s.items(): print(f"  saved activations B={B}: {v/2**30:.3f} GiB ({v/B/2**20:.1f} MiB/sample)")
per = (s[16] - s[8]) / 8
for B in (64, 128, 256):
    act = s[16] + per * (B - 16)
    print(f"EXTRAPOLATED B={B}: activations {act/2**30:.2f} GiB + fixed {fixed/2**30:.2f} = {(act+fixed)/2**30:.2f} GiB (excl. CUDA context ~0.5 GiB, allocator slack, transient peaks)")
