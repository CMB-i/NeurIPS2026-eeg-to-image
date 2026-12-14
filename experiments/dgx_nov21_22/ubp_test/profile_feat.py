import sys, time, torch, numpy as np
sys.path.insert(0, "/dgxa_home/se24ucse119/aux_concept")
from nbcfg import build_conf
from neuralbench.main import Experiment
from neuralset.events import etypes
import neuralset.extractors.image as im
from torchvision import transforms
from PIL import Image
IMG = "/dgxa_home/se24ucse119/neuralbench_storage/data/Xu2025Alljoined/download/stimuli/images/"
base = Experiment(**build_conf(33, "reve_harness_sealed_a", dataset=None)).data.target
print("batch_size", base.batch_size, "device", base.device, "torch threads", torch.get_num_threads(), "cuda", torch.cuda.is_available(), flush=True)
t = type(base)(**{**base.model_dump(exclude_defaults=True), "blur_ksize224": 51, "blur_fovea_g": 3.0})
T = lambda: torch.cuda.synchronize() if torch.cuda.is_available() else None
ims = [Image.open(IMG + f"{i:05d}.jpg").convert("RGB") for i in range(16)]
t0 = time.time(); bl = [im._UbpBlur(51, 3.0)(x) for x in ims]; T(); print(f"blur 16 imgs: {time.time()-t0:.2f}s", flush=True)
tr = transforms.Compose([transforms.Resize(518), transforms.ToTensor()])
t0 = time.time(); xs = [tr(x) for x in bl]; print(f"resize+totensor 16: {time.time()-t0:.2f}s", flush=True)
t0 = time.time(); _ = t.model; T(); print(f"model load: {time.time()-t0:.1f}s, model device {next(t.model.parameters()).device}", flush=True)
for rep in range(3):
    t0 = time.time(); inp = t.processor(images=[i.float() for i in xs[:8]], return_tensors="pt"); t1 = time.time() - t0
    t0 = time.time(); lat = t._extract_batched_latents(torch.stack(xs[:8]).to(t.model_device)); T(); t2 = time.time() - t0
    print(f"rep {rep}: processor 8 imgs {t1:.2f}s | full _extract_batched_latents 8 imgs {t2:.2f}s | pixel_values {tuple(inp['pixel_values'].shape)}", flush=True)
