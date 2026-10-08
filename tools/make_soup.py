"""Uniform weight soup of NeuralBench *_load.pt state dicts (CPU only).

    python tools/make_soup.py -o ~/adi_sub/soup2_load.pt \
        ~/adi_sub/shoH_best_load.pt ~/adi_sub/shoH_s34_best_load.pt

Float tensors are averaged in fp32 and cast back to their original dtype.
wrapped_model.bank_positions (fixed channel positions) and any non-float tensor
are copied from the first model after asserting they are identical in all models.
All models must have identical keys (in order) and shapes.
"""

import argparse
from pathlib import Path

import torch

BANK = "wrapped_model.bank_positions"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("members", nargs="+", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.members) < 2:
        parser.error("need at least two members")
    if args.out.exists():
        parser.error(f"{args.out} exists; refusing to overwrite")

    sds = [torch.load(p, map_location="cpu", weights_only=True) for p in args.members]
    first = sds[0]
    keys = list(first)
    assert BANK in first, f"{BANK} missing from {args.members[0]}"
    for p, sd in zip(args.members[1:], sds[1:]):
        assert list(sd) == keys, f"{p}: keys differ from {args.members[0]}"
        for k in keys:
            assert sd[k].shape == first[k].shape, f"{p}: shape of {k} differs"
        assert torch.equal(sd[BANK], first[BANK]), f"{p}: {BANK} differs"

    soup: dict[str, torch.Tensor] = {}
    n_avg = n_copy = 0
    for k in keys:
        if k == BANK or not first[k].is_floating_point():
            for p, sd in zip(args.members[1:], sds[1:]):
                assert torch.equal(sd[k], first[k]), f"{p}: non-averaged {k} differs"
            soup[k] = first[k].clone()
            n_copy += 1
        else:
            acc = torch.zeros_like(first[k], dtype=torch.float32)
            for sd in sds:
                acc += sd[k].to(torch.float32)
            soup[k] = (acc / len(sds)).to(first[k].dtype)
            n_avg += 1

    print(f"members={len(sds)} keys={len(keys)} averaged={n_avg} copied={n_copy}")
    avg_keys = [k for k in keys if k != BANK and first[k].is_floating_point()]
    mean_norm = torch.sqrt(sum((soup[k].double() ** 2).sum() for k in avg_keys))
    print(f"||mean||_2 = {mean_norm:.4f}")
    for p, sd in zip(args.members, sds):
        dist = torch.sqrt(sum(((sd[k].double() - soup[k].double()) ** 2).sum() for k in avg_keys))
        print(f"  L2(member - mean) = {dist:10.4f}  ({dist / mean_norm:.4%} of ||mean||)  {p.name}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
