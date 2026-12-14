### Environment patch not used by the sealed models: RKD-1 (train-only relational loss)

The installed NeuralBench 0.3.1 also carries RKD-1. It changes `pl_module.py` and `main.py`; see
`patches/neuralbench_pl_module_rkd1.diff`, `patches/neuralbench_main_rkd1.diff`, `patches/reve_harness_rkd.yaml`
and `patches/README_RKD1.md`.

- **What it does:** adds a train-only RKD-style relational auxiliary loss, `L = L_clip + λ·L_rel` with λ = 17.5.
- **When it's active:** only when env `NB_RKD=1` and `dummy.rkd > 0` (yaml `reve_harness_rkd`) are both set. Eval-only runs force λ = 0.
- **Effect when inactive:** the code path is bitwise identical to the unpatched module, and baseline cache uids are unchanged.
- **Sealed models:** it played no part in training or packaging any sealed model. All sealed-A runs predate it (installed 2026-11-19), and the export script and solver do not import NeuralBench.
- **Result:** the single experiment that used it lost (subj-agg top-5 0.1637 vs 0.1988).
