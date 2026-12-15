#!/usr/bin/env python
"""
Distributions of the normalized model inputs on random training crops: are any channels flattened
or saturated by the normalization, and how are the filter-bank outputs scaled?

Per channel, over all steps of the sampled crops (and separately over steps that carry a lidar
label): mean, standard deviation, 1st / 50th / 99th percentile, share of exact zeros (missing
values are zero-filled) and share outside [0, 1]. Usage: python input_distributions.py [--crops 400]
"""
import argparse

import numpy as np
import torch

from temporal_dataset import CHANNELS, TemporalCubes, worker_init
from temporal_model import FilterBank


def row(name, v):
    p = np.percentile(v, [1, 50, 99])
    return (f"{name:22s} mean {v.mean():6.3f}  sd {v.std():6.3f}  p1 {p[0]:6.3f}  p50 {p[1]:6.3f}  p99 {p[2]:6.3f}  "
            f"zero {100 * (v == 0).mean():5.1f}%  <0 {100 * (v < 0).mean():5.1f}%  >1 {100 * (v > 1).mean():5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=int, default=400)
    a = ap.parse_args()
    ds = TemporalCubes("train", "random", a.crops, seed=123)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=12, worker_init_fn=worker_init)
    bank = FilterBank(CHANNELS)
    allv, labv, bankv = [], [], []
    for b in loader:
        x, mask = b["x"], b["mask"]                      # (B, T, C, H, W), (B, T, H, W)
        xs = x[..., ::4, ::4]
        allv.append(xs.permute(2, 0, 1, 3, 4).reshape(len(CHANNELS), -1).numpy())
        lab = mask.flatten(2).any(2)                     # (B, T) steps with a label
        if lab.any():
            xl = x[lab]                                  # (n, C, H, W)
            labv.append(xl[..., ::4, ::4].permute(1, 0, 2, 3).reshape(len(CHANNELS), -1).numpy())
            bankv.append(bank(xl)[..., ::4, ::4].permute(1, 0, 2, 3).reshape(bank.n_out, -1).numpy())
    allv, labv, bankv = (np.concatenate(v, 1) for v in (allv, labv, bankv))
    print(f"{a.crops} training crops; {allv.shape[1]} sampled values per channel (all steps), {labv.shape[1]} (labelled steps)")
    print("\nALL STEPS")
    for i, c in enumerate(CHANNELS):
        print(row(c, allv[i]))
    print("\nLABELLED STEPS ONLY")
    for i, c in enumerate(CHANNELS):
        print(row(c, labv[i]))
    print("\nFILTER BANK OUTPUTS (labelled steps): standard deviation of each output")
    nb, i = len(bank.BASE), 0
    for k in bank.SCALES:
        for kind, n in (("mean", nb), ("std", nb), ("elev - mean", 1), ("grad x", 1), ("grad y", 1)):
            sd = bankv[i:i + n].std(1); mx = np.abs(bankv[i:i + n]).max(1); i += n
            print(f"  window {k:2d} px  {kind:11s}  sd " + " ".join(f"{s:.3f}" for s in sd) + f"   max |value| {mx.max():.2f}")
    print("  (order within mean/std: " + ", ".join(bank.BASE) + ")")


if __name__ == "__main__":
    main()
