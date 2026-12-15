#!/usr/bin/env python
"""
Learning-rate range test for the memory-only base model (CNN, terrain derivatives, filter bank,
ConvGRU; no totals, no SNODAS). From a fresh model, the learning rate is raised exponentially from
--lo to --hi over --steps batches and the training loss is recorded. Repeated for each seed.
Saves no model. Usage: python lr_range_test.py --out FIG.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from temporal_dataset import CHANNELS, TemporalCubes, worker_init
from temporal_model import build_model

DROP = ["cum_pdd", "cum_pr", "cum_sf", "snodas_sd", "snodas_swe"]


def run(seed, a):
    torch.manual_seed(seed); np.random.seed(seed)
    ds = TemporalCubes("train", "random", a.steps * 8, seed=seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=8, drop_last=True, num_workers=12, pin_memory=True, worker_init_fn=worker_init)
    keep = [i for i, c in enumerate(CHANNELS) if c not in DROP]
    model = build_model(len(CHANNELS), dict(no_temporal=False, bank=True, pixel=False, increment=False), keep=keep).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lo, weight_decay=1e-4)
    lrs, losses = [], []
    for i, b in enumerate(dl):
        lr = a.lo * (a.hi / a.lo) ** (i / (a.steps - 1))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y, mask = (b[k].cuda(non_blocking=True) for k in ("x", "y", "mask"))
        if mask.sum() == 0:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
        loss = ((pred.float() - y) ** 2)[mask].mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
        opt.step()
        lrs.append(lr); losses.append(loss.item())
        if not np.isfinite(losses[-1]):
            break
    return np.array(lrs), np.array(losses)


def smooth(v, k=25):
    v = np.nan_to_num(v, nan=np.nanmax(v[np.isfinite(v)]) if np.isfinite(v).any() else 1.0, posinf=1.0)
    pad = np.concatenate([np.full(k // 2, v[0]), v, np.full(k // 2, v[-1])])
    return np.array([np.median(pad[i:i + k]) for i in range(len(v))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", type=float, default=1e-5)
    ap.add_argument("--hi", type=float, default=1e-2)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(7, 4))
    res = {}
    for s in a.seeds:
        lrs, losses = run(s, a)
        sm = smooth(losses)
        res[s] = (lrs, losses, sm)
        ax.plot(lrs, sm, lw=2, label=f"seed {s}")
        print(f"seed {s}: {len(lrs)} batches")
        for lr in (1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2):
            j = int(np.argmin(np.abs(lrs - lr)))
            print(f"   lr {lr:.0e}  loss (running median of 25 batches) {sm[j] * 1e3:7.2f} e-3", flush=True)
    ax.axvline(3e-4, color="0.5", ls="--", lw=1); ax.text(3e-4, ax.get_ylim()[1], " current peak 3e-4", va="top", fontsize=8, color="0.3")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("learning rate"); ax.set_ylabel("training loss (running median of 25 batches)")
    ax.set_title("Learning-rate range test, memory-only base model"); ax.legend(frameon=False); ax.grid(alpha=0.2, which="both")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(a.out, dpi=150)
    json.dump({str(s): {"lr": r[0].tolist(), "loss": r[1].tolist()} for s, r in res.items()}, open(a.out.replace(".png", ".json"), "w"))


if __name__ == "__main__":
    main()
