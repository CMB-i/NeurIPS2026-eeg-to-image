"""CPU tests for the TEXT-1 patch (installed neuralbench pl_module.py / main.py).

Real data (xu2025alljoined_subjho, seed 34 recipe) and the real REVE harness model.
No uid folders are created (Experiment.run / setup_run are never called).

  T0 config: patched code keeps the baseline uids; auxc config differs from baseline ONLY by dummy;
     interlocks raise on env/yaml mismatch.
  T1 OFF: patched (env unset) vs ORIGINAL main.py.orig + pl_module.py.orig -> state_dict keys/values,
     train + val loss, all gradients and eval outputs bit-identical on a fixed real batch.
  T2 ON: finite loss = clip + 0.1*CE; finite non-zero grads on REVE encoder, pooled features, aux head;
     targets get no grad; ON y_pred path == model_forward; val step has no aux term.
  T3 labels: every train/val segment id < 16540, labels in [0, 1653], == parquet category_num,
     same id -> same label; test id 16540 raises.
  T4 save/reload: eval 1536-d outputs match within 1e-6 (strict reload, and *_load.pt -> baseline model);
     *_load.pt has the 146-key contract (== baseline key set/shapes); tools/export_submission.py runs.
"""

import copy
import importlib.util
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HOME = Path.home()
OUT = HOME / "post_deadline" / "text_run" / "test_out"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HOME / "aux_concept"))
from nbcfg import build_conf  # noqa: E402

for k in ("NB_TEXT", "NB_TEXT_EMB", "NB_AUX_CONCEPT", "NB_RKD", "NB_BANK"):
    os.environ.pop(k, None)
torch.set_num_threads(2)

import neuralbench  # noqa: E402
import neuralbench.main as nb_main  # noqa: E402
import neuralbench.pl_module as nb_pl  # noqa: E402

NB = Path(neuralbench.__file__).parent
FAIL = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    if not cond:
        FAIL.append(name)


def load_orig(modname, fname):
    import importlib.machinery
    path = str(NB / fname)  # non-.py suffix: give the loader explicitly
    spec = importlib.util.spec_from_file_location(
        f"neuralbench.{modname}", path,
        loader=importlib.machinery.SourceFileLoader(f"neuralbench.{modname}", path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


orig_pl = load_orig("pl_module_orig", "pl_module.py.orig.20261122")
orig_main = load_orig("main_orig", "main.py.orig.20261122")
orig_main.BrainModule = orig_pl.BrainModule
assert not hasattr(orig_pl, "concept_labels_from_segments")


def attach(module):
    module._trainer = types.SimpleNamespace(world_size=1)
    logs = {}
    module.log = lambda name, value, **kw: logs.__setitem__(name, value)
    return logs


def step(module, batch, name, seed=0):
    torch.manual_seed(seed)
    loss, y_pred, _ = module._run_step(batch, step_name=name, batch_idx=0)
    return loss, y_pred


# ---------------------------------------------------------------- T0 config / uid / interlocks
import numpy as _np, hashlib as _hl
TEXT_SHA = _hl.sha256(_np.load(HOME / "post_deadline/text/text_emb_train.npy").astype(_np.float32).tobytes()).hexdigest()[:16]
c_base = build_conf(33, "reve_harness_sealed_a", dataset=None)
c_aux = {**c_base, "dummy": {"text": 0.1, "text_emb": TEXT_SHA}}
c_sho = build_conf(34, "reve_harness")
diff = {k for k in set(c_base) | set(c_aux) if c_base.get(k) != c_aux.get(k)}
check("T0 text config differs from baseline only by dummy", diff == {"dummy"}, f"diff={sorted(diff)}")
e_base = nb_main.Experiment(**c_base)
e_aux = nb_main.Experiment(**c_aux)
check("T0 patched sealed_a s33 uid == d69579ce", e_base.infra.uid().endswith("d69579ce"))
check("T0 patched SHO-H s34 uid == 70dc0f6e", nb_main.Experiment(**c_sho).infra.uid().endswith("70dc0f6e"))
check("T0 text uid != baseline", e_aux.infra.uid() != e_base.infra.uid(), e_aux.infra.uid()[-8:])

loaders = e_base.data.prepare()
train_batch = next(iter(loaders["train"]))
val_batch = next(iter(loaders["val"]))
print("batch", tuple(train_batch.data["neuro"].shape), "val", tuple(val_batch.data["neuro"].shape), flush=True)


def build(exp_cls, conf, env=None):
    old = {k: os.environ.get(k) for k in ("NB_TEXT", "NB_TEXT_EMB")}
    for k in old:
        os.environ.pop(k, None)
    os.environ.update(env or {})
    try:
        exp = exp_cls(**conf)
        exp.prepare_pl_module(loaders["train"], loaders["val"])
        return exp._brain_module
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


for label, conf, env in [
    ("dummy without NB_TEXT", c_aux, {}),
    ("NB_TEXT=1 without dummy", c_base, {"NB_TEXT": "1"}),
    ("embedding sha mismatch", {**c_base, "dummy": {"text": 0.1, "text_emb": "0000000000000000"}}, {"NB_TEXT": "1"}),
]:
    try:
        build(nb_main.Experiment, conf, env)
        check(f"T0 interlock raises: {label}", False)
    except RuntimeError as err:
        check(f"T0 interlock raises: {label}", True, f"({str(err)[:70]})")

# ---------------------------------------------------------------- T1 OFF bit-identical
m_new = build(nb_main.Experiment, c_base)            # patched, env unset
m_old = build(orig_main.Experiment, c_base)          # original main + pl_module
check("T1 patched module is the patched class / text off",
      type(m_new) is nb_pl.BrainModule and m_new.text_lambda == 0 and not hasattr(m_new, "text_head"))
sd_new, sd_old = m_new.state_dict(), m_old.state_dict()
check("T1 state_dict keys identical (order too)", list(sd_new) == list(sd_old), f"n={len(sd_new)}")
check("T1 state_dict values bit-identical", all(torch.equal(sd_new[k], sd_old[k]) for k in sd_old))
check("T1 parameter names identical",
      [n for n, _ in m_new.named_parameters()] == [n for n, _ in m_old.named_parameters()])
for m in (m_new, m_old):
    attach(m)
    m.train()
l_new, p_new = step(m_new, train_batch, "train")
l_old, p_old = step(m_old, train_batch, "train")
check("T1 train loss bit-identical", torch.equal(l_new, l_old), f"{l_new.item()!r} vs {l_old.item()!r}")
check("T1 train y_pred bit-identical", torch.equal(p_new, p_old))
l_new.backward()
l_old.backward()
g_ok = all(
    (a.grad is None and b.grad is None) or torch.equal(a.grad, b.grad)
    for (_, a), (_, b) in zip(m_new.named_parameters(), m_old.named_parameters())
)
check("T1 all gradients bit-identical", g_ok)
NOGRAD_OFF = sorted(n for n, q in m_new.model.wrapped_model.named_parameters() if q.requires_grad and q.grad is None)
print(f"  baseline trainable encoder params with no grad (unused in forward): {len(NOGRAD_OFF)} {NOGRAD_OFF[:6]}", flush=True)
for m in (m_new, m_old):
    m.eval()
with torch.no_grad():
    lv_new, pv_new = step(m_new, val_batch, "val")
    lv_old, pv_old = step(m_old, val_batch, "val")
check("T1 val loss + eval outputs bit-identical", torch.equal(lv_new, lv_old) and torch.equal(pv_new, pv_old))
del m_old

# ---------------------------------------------------------------- T2 ON
AUX_ENV = {"NB_TEXT": "1"}
m_on = build(nb_main.Experiment, c_aux, AUX_ENV)
check("T2 text head present", isinstance(getattr(m_on, "text_head", None), torch.nn.Linear)
      and tuple(m_on.text_head.weight.shape) == (768, 512) and m_on.text_lambda == 0.1 and tuple(m_on._text_T.shape) == (1654, 768))
extra = sorted(set(m_on.state_dict()) - set(sd_new))
check("T2 extra state_dict keys are exactly the text head", extra == ["text_head.bias", "text_head.weight"], str(extra))
check("T2 shared keys keep order", [k for k in m_on.state_dict() if k in sd_new] == list(sd_new))
logs = attach(m_on)
m_on.train()
pooled = {}
def _keep(mod, inp, out):  # must return None (a returned value would replace the output)
    out.retain_grad()
    pooled["x"] = out


h = m_on.model.aggregation.register_forward_hook(_keep)
tgt = train_batch.data["target"]
loss, y_on = step(m_on, train_batch, "train")
h.remove()
clip, ce = logs.get("train/loss_clip"), logs.get("train/loss_text")
check("T2 losses logged", clip is not None and ce is not None and "train/loss" in logs, str(sorted(logs)))
check("T2 loss finite", bool(torch.isfinite(loss)), f"total={loss.item():.4f} clip={clip.item():.4f} text={ce.item():.4f} (ln64={math.log(64):.3f})")
check("T2 total == clip + 0.1*ce", torch.allclose(loss, clip + 0.1 * ce))
loss.backward()
enc = [(n, p) for n, p in m_on.model.wrapped_model.named_parameters() if p.requires_grad]
nograd_on = sorted(n for n, p in enc if p.grad is None)
check("T2 params without grad are exactly the baseline's unused ones", nograd_on == NOGRAD_OFF, f"{len(nograd_on)} vs {len(NOGRAD_OFF)}")
used = [(n, p) for n, p in enc if p.grad is not None]
enc_ok = all(torch.isfinite(p.grad).all() for _, p in used)
enc_nz = sum(float(p.grad.abs().sum()) > 0 for _, p in used)
check("T2 finite grads on all used trainable REVE encoder params", enc_ok, f"{enc_nz}/{len(used)} non-zero ({len(enc)} trainable)")
check("T2 most used encoder params get non-zero grad", enc_nz >= 0.9 * len(used))
px = pooled["x"]
check("T2 pooled features [B,512] get finite non-zero grad",
      px.shape[-1] == 512 and px.grad is not None and torch.isfinite(px.grad).all() and px.grad.abs().sum() > 0)
hw = m_on.text_head.weight.grad
check("T2 text head grads finite non-zero", hw is not None and torch.isfinite(hw).all() and hw.abs().sum() > 0)
pw = m_on.model.probe.weight.grad
check("T2 1536-d probe grads finite non-zero", pw is not None and torch.isfinite(pw).all() and pw.abs().sum() > 0)
check("T2 DINO targets get no grad", not tgt.requires_grad and tgt.grad is None)
own = {id(p) for p in m_on.model.parameters()} | {id(p) for p in m_on.text_head.parameters()} | {id(p) for p in m_on.loss.parameters()}
check("T2 no other trainable params", all(id(p) in own for p in m_on.parameters()))
# CE grads must not move the 1536 probe: compare grad from CE alone
m_on.zero_grad()
torch.manual_seed(0)
emb = m_on.model_forward_embedding(train_batch)
ce_only = nb_pl.text_clip_loss(m_on.text_head(emb), m_on._text_T[nb_pl.concept_labels_from_segments(train_batch.segments)])
ce_only.backward()
check("T2 text loss alone gives no grad to the 1536-d probe", m_on.model.probe.weight.grad is None or m_on.model.probe.weight.grad.abs().sum() == 0)
m_on.zero_grad()
m_on.eval()
with torch.no_grad():
    torch.manual_seed(0)
    a = m_on.model.probe(m_on.model_forward_embedding(val_batch))
    torch.manual_seed(0)
    b = m_on.model_forward(val_batch)
check("T2 ON-path y_pred (probe(emb)) == model_forward", torch.equal(a, b))
logs.clear()
with torch.no_grad():
    lv, _ = step(m_on, val_batch, "val")
check("T2 val step has no text term", "val/loss_text" not in logs and "val/loss" in logs)

# ---------------------------------------------------------------- T3 labels
meta = pd.read_parquet(HOME / "neuralbench_storage/data/Xu2025Alljoined/download/preprocessed_eeg/experiment_metadata_categories.parquet")
cat = dict(zip(meta.fname, meta.category_num))
for split in ("train", "val"):
    segs = loaders[split].dataset.segments
    fps = [s.trigger.filepath for s in segs]
    ids = np.array([int(Path(f).stem) for f in fps])
    lab = nb_pl.concept_labels_from_segments(segs).numpy()
    check(f"T3 {split}: all ids < 16540", ids.max() < 16540 and ids.min() >= 0, f"n={len(ids)} ids [{ids.min()},{ids.max()}] unique={len(set(ids))}")
    check(f"T3 {split}: labels in [0,1653]", lab.min() >= 0 and lab.max() <= 1653, f"[{lab.min()},{lab.max()}] concepts={len(set(lab))}")
    check(f"T3 {split}: label == parquet category_num", all(cat[Path(f).name] == l for f, l in zip(fps, lab)))
    df = pd.DataFrame({"i": ids, "l": lab})
    check(f"T3 {split}: same image id -> same label", (df.groupby("i").l.nunique() == 1).all(), f"ids with >1 window: {(df.i.value_counts() > 1).sum()}")
fake = lambda fp: types.SimpleNamespace(trigger=types.SimpleNamespace(filepath=fp))
p = "/x/stimuli/images/"
lab = nb_pl.concept_labels_from_segments([fake(p + "00007.jpg"), fake(p + "00007.jpg"), fake(p + "00010.jpg"), fake(p + "16539.jpg")])
check("T3 synthetic: duplicates equal, 7->0, 10->1, 16539->1653", lab.tolist() == [0, 0, 1, 1653])
for bad in ("16540.jpg", "16739.jpg"):
    try:
        nb_pl.concept_labels_from_segments([fake(p + bad)])
        check(f"T3 test id {bad} raises", False)
    except ValueError:
        check(f"T3 test id {bad} raises", True)

# ---------------------------------------------------------------- T4 save / reload / export
with torch.no_grad():
    for prm in m_on.parameters():
        prm.add_(1e-3 * torch.randn_like(prm))  # move off the init so the check is meaningful
ck = OUT / "aux_module_state.pt"
torch.save({"state_dict": m_on.state_dict()}, ck)
m_re = build(nb_main.Experiment, c_aux, AUX_ENV)
missing, unexpected = m_re.load_state_dict(torch.load(ck, weights_only=True)["state_dict"], strict=True)
m_on.eval()
m_re.eval()
with torch.no_grad():
    o1, o2 = m_on.model_forward(val_batch), m_re.model_forward(val_batch)
d = float((o1 - o2).abs().max())
check("T4 strict reload: eval 1536-d outputs match within 1e-6", o1.shape[-1] == 1536 and d <= 1e-6, f"max|diff|={d:.2e}")
sd = torch.load(ck, weights_only=True)["state_dict"]
load_pt = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}  # docs/SEALED_RETRAIN.md step 1
base_lp = torch.load(HOME / "adi_sub/sealedA_s33_load.pt", weights_only=True, map_location="cpu")
check("T4 *_load.pt has 146 keys == baseline key set", len(load_pt) == 146 and set(load_pt) == set(base_lp), f"n={len(load_pt)}")
check("T4 *_load.pt shapes == baseline", all(load_pt[k].shape == base_lp[k].shape for k in base_lp))
check("T4 no text key leaks into *_load.pt", not any("text" in k for k in load_pt))
lp_path = OUT / "aux_test_load.pt"
torch.save(load_pt, lp_path)
m_b = build(nb_main.Experiment, c_base)  # plain baseline module (no head)
m_b.model.load_state_dict(load_pt, strict=True)
m_b.eval()
with torch.no_grad():
    o3 = m_b.model_forward(val_batch)
d3 = float((o1 - o3).abs().max())
check("T4 *_load.pt into a baseline model: outputs match within 1e-6", d3 <= 1e-6, f"max|diff|={d3:.2e}")
r = subprocess.run([sys.executable, str(HOME / "neurips2026-eeg-to-image/tools/export_submission.py"), str(lp_path),
                    str(OUT / "aux_test_weights.pt"), "--channels", "xu2025"], capture_output=True, text=True)
check("T4 tools/export_submission.py succeeds on the text *_load.pt", r.returncode == 0, (r.stdout + r.stderr).strip()[-300:])

# ---------------------------------------------------------------- T5 text rows + lambda calibration
import json as _json
prompts = _json.load(open(HOME / "post_deadline/text/prompts_train.json"))
names = meta[meta.partition == "stim_train"].drop_duplicates("category_num").set_index("category_num").category_name
ok_rows = all(prompts[c] == "a photo of a " + str(names[c]).replace("_", " ") for c in range(1654))
check("T5 text row c == prompt of parquet category_name for concept c (all 1654)", ok_rows)
lab0 = nb_pl.concept_labels_from_segments(train_batch.segments)
check("T5 batch targets are rows of the embedding file", torch.equal(m_on._text_T[lab0].cpu(), torch.as_tensor(_np.load(HOME / "post_deadline/text/text_emb_train.npy"))[lab0]))
m_cal = build(nb_main.Experiment, c_aux, AUX_ENV)
m_cal.train()
ratios = []
it = iter(loaders["train"])
for i in range(8):
    b = next(it)
    torch.manual_seed(i)
    emb = m_cal.model_forward_embedding(b)
    t = b.data["target"]
    t = t.squeeze(1) if t.ndim == 3 and t.shape[1] == 1 else t
    l_clip = m_cal.loss(m_cal.model.probe(emb), t)
    l_txt = nb_pl.text_clip_loss(m_cal.text_head(emb), m_cal._text_T[nb_pl.concept_labels_from_segments(b.segments)])
    g1 = torch.autograd.grad(l_clip, emb, retain_graph=True)[0].norm().item()
    g2 = torch.autograd.grad(l_txt, emb)[0].norm().item()
    ratios.append(g1 / g2)
    print(f"  calib batch {i}: L_clip {l_clip.item():.4f} L_text {l_txt.item():.4f} |dL_clip/demb| {g1:.4e} |dL_text/demb| {g2:.4e} ratio {g1 / g2:.4f}", flush=True)
lam = 0.1 * float(_np.median(ratios))
print(f"CALIBRATION: lambda = 0.1 * median(|g_clip| / |g_text|) = {lam:.4f} (ratios {[round(r, 4) for r in ratios]})")
check("T5 calibration finite", _np.isfinite(lam) and lam > 0)

print("\nSUMMARY:", "ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
