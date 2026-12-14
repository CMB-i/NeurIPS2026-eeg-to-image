"""Build NeuralBench Experiment configs from a temp copy of installed defaults (pattern of tools/nb_cpu_check.py)."""
import re, shutil, tempfile
from pathlib import Path
_TMP = {}
def build_conf(seed, model, dataset="xu2025alljoined_subjho", checkpoint=None, save_preds=False, eval_only=False):
    import neuralbench.experiment_config as ec
    src = Path(ec.DEFAULTS_DIR) if "src" not in _TMP else _TMP["src"]
    _TMP.setdefault("src", src)
    key = (seed, save_preds, eval_only)
    if key not in _TMP:
        tmp = Path(tempfile.mkdtemp()) / "defaults"
        shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("*.job*", "*.bak*", "*.pre*", "*.orig*", "__pycache__"))
        g = (src / "grid.yaml").read_text()
        g, n = re.subn(r"^seed:\s*\n(?:[ \t]+-[ \t]*\d+[ \t]*\n)+", f"seed:\n  - {seed}\n", g, flags=re.M)
        assert n == 1
        (tmp / "grid.yaml").write_text(g)
        cfg = re.sub(r"^(eval_only|save_test_predictions):.*\n", "", (src / "config.yaml").read_text(), flags=re.M)
        extra = ("\nsave_test_predictions: true" if save_preds else "") + ("\neval_only: true" if eval_only else "")
        cfg = re.sub(r"^seed: (.*)$", lambda m: m.group(0) + extra, cfg, count=1, flags=re.M)
        (tmp / "config.yaml").write_text(cfg)
        _TMP[key] = tmp
    ec.DEFAULTS_DIR = _TMP[key]
    try:
        confs = ec.build_experiment_configs("eeg", "image", model=model, dataset=dataset,
                                            checkpoint=checkpoint, retry=True, quiet=True)
    finally:
        ec.DEFAULTS_DIR = src
    assert len(confs) == 1
    return confs[0]
