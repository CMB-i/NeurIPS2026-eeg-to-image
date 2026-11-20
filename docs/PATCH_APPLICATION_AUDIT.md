# NeuralBench 0.3.1 patch application audit

**Scope:** Task 2 only. Patches and dataset YAMLs were applied to the cloned audit environment. No training, Slurm submission, checkpoint, prediction, registry, backup, or Git-history action was performed.

**Source environment:** `/dgxa_home/se24ucse099/miniconda3/envs/neuralbench`  
**Audit environment:** `/dgxa_home/se24ucse099/NeurIPS2026-eeg-to-image/.audit_envs/eeg2img_audit`  
**Installed package root:** `/dgxa_home/se24ucse099/NeurIPS2026-eeg-to-image/.audit_envs/eeg2img_audit/lib/python3.12/site-packages/neuralbench`

## Results

| File | Patch applied | Exact target path | Snapshot comparison | Status |
|---|---|---|---|---|
| `main.py` | Yes, `patches/neuralbench_main.py.diff` | `.audit_envs/eeg2img_audit/lib/python3.12/site-packages/neuralbench/main.py` | `cmp` equal to `patches/current_neuralbench_main.py`; SHA-256 `3a74ce3157ce82f918b99cbcdadd8f7d969b452afd0dce56c323b78f5ab653c5` | PASS |
| `model_factory.py` | Yes, `patches/neuralbench_model_factory.py.diff` | `.audit_envs/eeg2img_audit/lib/python3.12/site-packages/neuralbench/model_factory.py` | `cmp` equal to `patches/current_neuralbench_model_factory.py`; SHA-256 `f2e36361465ed9a8594784fb66fdbd5e98a3b729cec2374c71cb30bac8bd52b1` | PASS |
| `defaults/config.yaml` | Yes, `patches/neuralbench_defaults_config.yaml.diff` | `.audit_envs/eeg2img_audit/lib/python3.12/site-packages/neuralbench/defaults/config.yaml` | `cmp` equal to `patches/current_neuralbench_defaults_config.yaml`; SHA-256 `fe4d1eb46b931c5b793c009c044a3cb0602caec2d839b43ee32586a7a387107a` | PASS |
| `tasks/eeg/image/config.yaml` | Yes, `patches/neuralbench_tasks_eeg_image_config.yaml.diff` | `.audit_envs/eeg2img_audit/lib/python3.12/site-packages/neuralbench/tasks/eeg/image/config.yaml` | `cmp` equal to `patches/current_neuralbench_tasks_eeg_image_config.yaml`; SHA-256 `716ef349329f41d5fa1b4510c621d167ceccb4aff6d5c5bf5a8aba336f302e96` | PASS |
| SHO-H dataset YAML files | Copied existing project files, no diff applied | `.audit_envs/eeg2img_audit/lib/python3.12/site-packages/neuralbench/tasks/eeg/image/datasets/xu2025alljoined.yaml` and `.../xu2025alljoined_subjho.yaml` | Both `cmp` equal to their corresponding `patches/current_neuralbench_tasks_eeg_image_datasets_*.yaml` snapshots. SHA-256 values below. | PASS |

Dataset SHA-256 values:

| Installed file | SHA-256 |
|---|---|
| `xu2025alljoined.yaml` | `5e5efa46224f30a945239604ebfc3cc0b08ed030b2de61c64bffce6a602dd201` |
| `xu2025alljoined_subjho.yaml` | `f18c756c14b52aeeee0710fcd82304983311e0bb93049dcb27da709b03d58925` |

The SHO-H configuration is the existing project YAML: it selects test-only subjects `Xu2025Alljoined/9`, `/12`, `/15`, and `/18`, and train-only trials from other subjects. The `xu2025alljoined.yaml` source config is copied too because the SHO-H YAML documents that its source block is identical for cache reuse. Both copied files match their authoritative `current_neuralbench_...` snapshots byte-for-byte.

## Patch inspection and application

The four diffs' target paths named `/dgxa_home/se24ucse119/...`, which is not the cloned environment. The installed layout was inspected and resolved to the paths in the table. Temporary patch copies under `/tmp` changed only the two unified-diff header path labels to the corresponding relative target path; hunk contents were not changed. Each patch passed a dry run before any patch was applied.

Dry-run output:

```text
### DRY-RUN neuralbench_main.py.diff
checking file main.py
### DRY-RUN neuralbench_model_factory.py.diff
checking file model_factory.py
### DRY-RUN neuralbench_defaults_config.yaml.diff
checking file defaults/config.yaml
### DRY-RUN neuralbench_tasks_eeg_image_config.yaml.diff
checking file tasks/eeg/image/config.yaml
```

Patch application output:

```text
### APPLY neuralbench_main.py.diff
patching file main.py
### APPLY neuralbench_model_factory.py.diff
patching file model_factory.py
### APPLY neuralbench_defaults_config.yaml.diff
patching file defaults/config.yaml
### APPLY neuralbench_tasks_eeg_image_config.yaml.diff
patching file tasks/eeg/image/config.yaml
### COPIED xu2025alljoined_subjho.yaml from authoritative current snapshot
```

The project YAML `patches/xu2025alljoined.yaml` was subsequently copied as the source config companion, along with `patches/xu2025alljoined_subjho.yaml`.

## Exact commands

Patch-header path adaptation used to create temporary copies (the source diffs remain unchanged):

```bash
python3 - <<'PY'
from pathlib import Path
mapping={
 'neuralbench_main.py.diff':'main.py',
 'neuralbench_model_factory.py.diff':'model_factory.py',
 'neuralbench_defaults_config.yaml.diff':'defaults/config.yaml',
 'neuralbench_tasks_eeg_image_config.yaml.diff':'tasks/eeg/image/config.yaml',
}
for src,target in mapping.items():
    lines=(Path('patches')/src).read_text().splitlines(True)
    seen=0
    for i,line in enumerate(lines):
        if line.startswith('--- '):
            lines[i]='--- '+target+'\n'; seen+=1
        elif line.startswith('+++ '):
            lines[i]='+++ '+target+'\n'; seen+=1
        if seen==2: break
    if seen!=2: raise SystemExit(f'{src}: missing unified diff headers')
    Path('/tmp/task2_'+src).write_text(''.join(lines))
PY
```

Dry run and apply commands (run once per listed patch, in order):

```bash
pkg=/dgxa_home/se24ucse099/NeurIPS2026-eeg-to-image/.audit_envs/eeg2img_audit/lib/python3.12/site-packages/neuralbench
/usr/bin/patch --dry-run --batch --forward -p0 -d "$pkg" < /tmp/task2_neuralbench_main.py.diff
/usr/bin/patch --dry-run --batch --forward -p0 -d "$pkg" < /tmp/task2_neuralbench_model_factory.py.diff
/usr/bin/patch --dry-run --batch --forward -p0 -d "$pkg" < /tmp/task2_neuralbench_defaults_config.yaml.diff
/usr/bin/patch --dry-run --batch --forward -p0 -d "$pkg" < /tmp/task2_neuralbench_tasks_eeg_image_config.yaml.diff

/usr/bin/patch --batch --forward -p0 -d "$pkg" < /tmp/task2_neuralbench_main.py.diff
/usr/bin/patch --batch --forward -p0 -d "$pkg" < /tmp/task2_neuralbench_model_factory.py.diff
/usr/bin/patch --batch --forward -p0 -d "$pkg" < /tmp/task2_neuralbench_defaults_config.yaml.diff
/usr/bin/patch --batch --forward -p0 -d "$pkg" < /tmp/task2_neuralbench_tasks_eeg_image_config.yaml.diff
cp patches/xu2025alljoined.yaml "$pkg/tasks/eeg/image/datasets/xu2025alljoined.yaml"
cp patches/xu2025alljoined_subjho.yaml "$pkg/tasks/eeg/image/datasets/xu2025alljoined_subjho.yaml"
```

Snapshot comparisons were run with `cmp -s <installed-file> <snapshot>`; each of the six comparisons listed above returned exit code `0`. SHA-256 was computed using `sha256sum <installed-file> <snapshot>`.

## Discrepancy and original-environment check

Before copying the project dataset YAMLs, the clone's preexisting `xu2025alljoined.yaml` did not match the project snapshot: it lacked the `timelines.infra` block (`backend: ProcessPool`, `folder: CACHE_DIR`, `max_jobs: 1`). This was identified with `diff -u`. The existing project YAML was copied into the clone without editing values; it now matches the authoritative snapshot. The original `neuralbench` dataset file was not modified.

The four original-environment files were SHA-256 hashed before patching and checked again afterward. All were unchanged:

| Original installed file | Before and after SHA-256 | Result |
|---|---|---|
| `neuralbench/main.py` | `9cd82743dc986dc09b16822172b67ebb09d6a8418fc3ade9d5a4de3ce08559db` | UNCHANGED |
| `neuralbench/model_factory.py` | `a33a8a494097543c68c6de7bad107abc8b1f1583e37002486ece1e976a8e261a` | UNCHANGED |
| `neuralbench/defaults/config.yaml` | `d81848f68eb4adb92cc34ff4e341c758dcabdda3bd9a26e6964fec7134555f9a` | UNCHANGED |
| `neuralbench/tasks/eeg/image/config.yaml` | `0862fd8470d7358bf212ecf718ca33e4ded983405e7de5eaf239d8f636f381a2` | UNCHANGED |

No patch application failed. The original environment and the four source diff files/snapshot files were not modified. **Stop point: Task 2 complete; Task 3 and the SHO-H Slurm job have not been started.**
