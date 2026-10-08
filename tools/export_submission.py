#!/usr/bin/env python
"""Export a NeuralBench REVE checkpoint (``*_load.pt``) to a Codabench ``weights.pt``.

    ~/miniconda3/envs/neuralbench/bin/python tools/export_submission.py \
        ~/adi_sub/shoH_best_load.pt submission/weights.pt [--channels xu2025|things63]

Input: the ``*_load.pt`` made from a Lightning ``best.ckpt`` by stripping the leading
``model.`` (keys ``wrapped_model.model.*``, ``wrapped_model.bank_positions``, ``probe.*``).

Output (loads with ``torch.load(..., weights_only=True)``):
    reve            braindecode REVE state_dict (n_chans=N, n_times=200, n_outputs=2)
    head.weight     (1536, 512)   linear probe on the token mean
    head.bias       (1536,)
    bank_positions  (N, 3)        electrode xyz used in training, in ``ch_names`` order
    ch_names        list[str]     training channel order: --channels xu2025 (Emotiv, N=32,
                                  default) or things63 (THINGS-EEG2, N=63)
    preprocess      dict          n_times / clamp / eps of the in-model block
    source          str           input path (provenance)

The channel order is checked: ``bank_positions`` from the checkpoint must equal REVE's
position bank looked up by ``ch_names``; otherwise the order is wrong and export aborts.
"""

import argparse
from pathlib import Path

import torch

# Training channel orders (cache headers / job logs). Select with --channels.
XU2025_32 = [
    "Cz", "FCz", "AFz", "Fp1", "F5", "F1", "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7",
    "PO7", "PO3", "O1", "Pz", "POz", "Oz", "O2", "PO4", "PO8", "P8", "P6", "P4", "P2",
    "CP2", "CP4", "CP6", "F2", "F6", "Fp2",
]
THINGS_63 = [
    "Fp1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5", "CP1", "Pz", "P3", "P7",
    "O1", "Oz", "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2",
    "F4", "F8", "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3", "FCz", "C1", "C5", "TP7",
    "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4", "PO8", "P6", "P2", "CPz", "CP4", "TP8", "C6",
    "C2", "FC4", "FT8", "F6", "F2", "AF4", "AF8",
]
CHANNEL_SETS = {"xu2025": XU2025_32, "things63": THINGS_63}
PREFIX = "wrapped_model.model."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("load_pt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--channels", choices=sorted(CHANNEL_SETS), default="xu2025",
                    help="training channel order of the checkpoint (verified against its bank)")
    args = ap.parse_args()
    ch_names = CHANNEL_SETS[args.channels]

    ck = torch.load(args.load_pt, map_location="cpu", weights_only=True)
    reve = {k[len(PREFIX):]: v.clone() for k, v in ck.items() if k.startswith(PREFIX)}
    bank = ck["wrapped_model.bank_positions"].clone()
    head_w, head_b = ck["probe.weight"].clone(), ck["probe.bias"].clone()
    extra = sorted(set(ck) - {PREFIX + k for k in reve}
                   - {"wrapped_model.bank_positions", "probe.weight", "probe.bias"})
    if extra:
        raise SystemExit(f"unexpected keys in {args.load_pt}: {extra}")
    if bank.shape != (len(ch_names), 3) or tuple(head_w.shape) != (1536, 512):
        raise SystemExit(f"unexpected shapes: bank {tuple(bank.shape)} head {tuple(head_w.shape)}")

    from braindecode.models.reve import RevePositionBank
    ref = RevePositionBank()(ch_names)
    if not torch.allclose(ref, bank, atol=1e-6):
        raise SystemExit(f"bank_positions do not match --channels {args.channels} order: "
                         "channel order is wrong")

    from braindecode.models import REVE
    # strict=True raises on any missing/unexpected key or shape mismatch
    REVE(n_chans=len(ch_names), n_times=200, n_outputs=2).load_state_dict(reve, strict=True)

    out = {
        "reve": reve,
        "head.weight": head_w,
        "head.bias": head_b,
        "bank_positions": bank,
        "ch_names": list(ch_names),
        "preprocess": {"n_times": 200, "clamp": 15.0, "eps": 1e-6},
        "source": str(args.load_pt),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    torch.load(args.out, map_location="cpu", weights_only=True)  # must reload safely
    print(f"reve tensors {len(reve)} | head {tuple(head_w.shape)} | bank {tuple(bank.shape)} "
          f"| channel order verified against REVE position bank | wrote {args.out} "
          f"({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
