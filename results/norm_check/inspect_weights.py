"""Part A: identify teammate weights.pt; compare to things_best_load.pt and THINGS-H-ep10 best.ckpt.
Read-only. Usage: python inspect_weights.py <weights.pt> [...]"""
import hashlib, sys
from collections import Counter
from pathlib import Path
import torch

HOME = Path.home()
LOAD = HOME / "adi_sub/things_best_load.pt"
EP10 = Path(next((HOME / "neuralbench_storage/save/neuralbench.main.Experiment.run,1").glob("*924-00e1a5e5"))) / "best.ckpt"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()

def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "/"))
        elif torch.is_tensor(v):
            out[pre + k] = v
        else:
            out[pre + k] = ("NON-TENSOR", type(v).__name__)
    return out

def to_load_layout(sd):
    """teammate ReveClip keys -> load-file keys."""
    m = {}
    for k, v in sd.items():
        if k.startswith("reve."): m["wrapped_model.model." + k[5:]] = v
        elif k == "bank_positions": m["wrapped_model.bank_positions"] = v
        elif k.startswith("head."): m["probe." + k[5:]] = v
        else: m["UNMAPPED:" + k] = v
    return m

def compare(a, b, tag):
    common = sorted(set(a) & set(b))
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    shape_mis = [k for k in common if a[k].shape != b[k].shape]
    diffs = {k: float((a[k].double() - b[k].double()).abs().max()) for k in common
             if k not in shape_mis and a[k].numel()}
    mx = max(diffs.values()) if diffs else float("nan")
    n_eq = sum(v == 0 for v in diffs.values())
    print(f"[{tag}] common {len(common)} | only teammate {len(only_a)} {only_a[:5]} | "
          f"only ref {len(only_b)} {only_b[:5]} | shape mismatch {shape_mis[:5]}")
    print(f"[{tag}] max|diff| over all common tensors = {mx:.6g}; tensors bit-identical: {n_eq}/{len(diffs)}")
    for grp in ("wrapped_model.model.", "wrapped_model.bank_positions", "probe."):
        g = [v for k, v in diffs.items() if k.startswith(grp)]
        if g: print(f"[{tag}]   {grp:30s} n={len(g):4d} max|diff|={max(g):.6g}")
    top = sorted(diffs.items(), key=lambda kv: -kv[1])[:5]
    print(f"[{tag}]   largest: " + "; ".join(f"{k}={v:.4g}" for k, v in top))

ref = torch.load(LOAD, map_location="cpu", weights_only=True, mmap=True)
print(f"things_best_load.pt: {len(ref)} keys, sha256 {sha(LOAD)}")
ck = torch.load(EP10, map_location="cpu", weights_only=False, mmap=True)
ep = {k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
print(f"ep10 best.ckpt: {EP10}\n  epoch {ck.get('epoch')} step {ck.get('global_step')}; state_dict {len(ck['state_dict'])} keys, "
      f"dropped non-model.: {[k for k in ck['state_dict'] if not k.startswith('model.')]}; converted {len(ep)} keys")
del ck

for p in map(Path, sys.argv[1:]):
    print("\n" + "=" * 100 + f"\n{p}\n  size {p.stat().st_size} B  sha256 {sha(p)}")
    obj = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    print(f"  top-level type {type(obj).__name__}, top-level keys {len(obj)}")
    nested = [k for k, v in obj.items() if isinstance(v, dict)]
    print(f"  nested dicts at top level: {nested}")
    f = flat(obj)
    tens = {k: v for k, v in f.items() if torch.is_tensor(v)}
    print(f"  tensors {len(tens)}, non-tensor entries {len(f) - len(tens)}; total params "
          f"{sum(v.numel() for v in tens.values()):,}; dtypes {Counter(str(v.dtype) for v in tens.values())}")
    print(f"  key prefixes (first component): {Counter(k.split('.')[0] for k in tens)}")
    print(f"  key prefixes (two components): {Counter('.'.join(k.split('.')[:2]) for k in tens).most_common(12)}")
    for k in ("bank_positions", "head.weight", "head.bias"):
        print(f"  {k}: {tuple(tens[k].shape) if k in tens else 'ABSENT'}")
    if "bank_positions" in tens:
        print(f"  bank_positions[:3] =\n{tens['bank_positions'][:3]}")
    # repeated-architecture check: several REVE models would show duplicated layer sets
    blocks = sorted({k.split('.')[3] for k in tens if k.startswith('reve.transformer.layers.')} , key=int) \
        if any(k.startswith('reve.transformer.layers.') for k in tens) else []
    print(f"  reve transformer layer indices: {blocks}")
    m = to_load_layout(tens)
    beyond = sorted(set(m) - set(ref))
    print(f"  tensors beyond the {len(ref)}-key layout of things_best_load.pt: {len(beyond)} {beyond[:10]}")
    print(f"  load-layout keys missing from teammate file: {sorted(set(ref) - set(m))[:10]}")
    compare(m, ref, "vs things_best_load")
    compare(m, ep, "vs THINGS-H-ep10 best.ckpt (converted)")
    compare({k: v for k, v in ep.items() if k in ref}, ref, "ep10 vs things_best_load (sanity)")
