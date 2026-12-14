"""CLIP ViT-L/14 text embeddings (projection space, 768-d, L2-normalised) of 'a photo of a {concept}'.
train: 1654 rows in category_num order (== image_id // 10 for stim_train). test: 200 rows (diagnostic only,
never loaded by training)."""
import hashlib, json
import numpy as np, pandas as pd, torch
from transformers import CLIPTextModelWithProjection, CLIPTokenizer
M = "openai/clip-vit-large-patch14"
d = pd.read_parquet("/dgxa_home/se24ucse119/neuralbench_storage/data/Xu2025Alljoined/download/preprocessed_eeg/experiment_metadata_categories.parquet")
tr = d[d.partition == "stim_train"].copy(); te = d[d.partition == "stim_test"].copy()
tr["iid"] = tr.fname.str.slice(0, 5).astype(int); te["iid"] = te.fname.str.slice(0, 5).astype(int)
assert (tr.category_num == tr.iid // 10).all()
names_tr = tr.groupby("category_num").category_name.agg(lambda s: s.unique()[0]).sort_index()
assert list(names_tr.index) == list(range(1654)) and tr.groupby("category_num").category_name.nunique().max() == 1
names_te = te.sort_values("iid").category_name.tolist()
assert len(names_te) == 200 and not set(names_te) & set(names_tr)
tok = CLIPTokenizer.from_pretrained(M); model = CLIPTextModelWithProjection.from_pretrained(M).eval()
def enc(names):
    prompts = [f"a photo of a {n.replace('_', ' ')}" for n in names]
    out = []
    with torch.no_grad():
        for i in range(0, len(prompts), 128):
            t = tok(prompts[i:i + 128], padding=True, return_tensors="pt")
            out.append(torch.nn.functional.normalize(model(**t).text_embeds, dim=-1))
    return prompts, torch.cat(out).numpy().astype(np.float32)
for split, names in (("train", list(names_tr)), ("test", names_te)):
    prompts, E = enc(names)
    np.save(f"text_emb_{split}.npy", E)
    json.dump(prompts, open(f"prompts_{split}.json", "w"))
    print(split, E.shape, "finite", np.isfinite(E).all(), "sha256", hashlib.sha256(E.tobytes()).hexdigest()[:16], "| e.g.", prompts[:3])
Etr = np.load("text_emb_train.npy"); S = Etr @ Etr.T; np.fill_diagonal(S, -1)
print("train text: mean off-diag cos %.3f, max %.3f, rows with a near-duplicate (>0.98): %d" % (S[S > -1].mean(), S.max(), (S.max(1) > 0.98).sum()))
