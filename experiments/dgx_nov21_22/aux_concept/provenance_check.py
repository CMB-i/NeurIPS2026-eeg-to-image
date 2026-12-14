"""shoH_s34_best_load.pt must equal 70dc0f6e best.ckpt with model.* kept and the prefix stripped."""
import glob, sys, torch
ck = torch.load(glob.glob("/dgxa_home/se24ucse119/neuralbench_storage/save/neuralbench.main.Experiment.run,1/seed=34*70dc0f6e/best.ckpt")[0],
                map_location="cpu", weights_only=True)["state_dict"]
lp = torch.load("/dgxa_home/se24ucse119/adi_sub/shoH_s34_best_load.pt", map_location="cpu", weights_only=True)
conv = {k[6:]: v for k, v in ck.items() if k.startswith("model.")}
ok = set(conv) == set(lp) and len(lp) == 146 and all(torch.equal(conv[k], lp[k]) for k in lp)
print(f"[{'PASS' if ok else 'FAIL'}] P shoH_s34_best_load.pt == 70dc0f6e best.ckpt (146 keys, bit-identical)")
sys.exit(0 if ok else 1)
