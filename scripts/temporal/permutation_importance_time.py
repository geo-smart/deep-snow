#!/usr/bin/env python
"""
Permutation importance of the time-varying input categories of a temporal model, separating the
observation at the scored date from the history before it.

For each category and each flight step s present in a batch, the category's channels are swapped
with those of another sample of the batch (as in permutation_importance.py) in one of three ways,
the model is rerun, and the squared error is accumulated at the labelled pixels of step s only:

  all      every step (what permutation_importance.py does)
  current  step s only: the history is intact, the current observation is wrong
  history  every step before s: the current observation is intact, the history is wrong

The model is causal, so steps after s do not matter. Static inputs are left out (the split has no
meaning for them). Note that the weather category contains running totals (cum_pr, cum_sf,
cum_pdd), whose value at step s already summarizes the season, so "current" is not a single-date
observation for that category.

Writes <run>/permutation_importance_time_<split>.json.
Usage: python permutation_importance_time.py --run f3_trainval_widest_last --split test
"""
import argparse
import json

import torch

import temporal_dataset as td
from temporal_dataset import CHANNELS, ROOT, S2_BANDS, SD_MAX, TemporalCubes, worker_init
from temporal_model import build_model

CATEGORIES = {"SNODAS": ["snodas_sd", "snodas_swe"],
              "Sentinel-2": [f"s2_{b}" for b in S2_BANDS] + ["s2_ndsi", "s2_ndvi", "s2_valid"],
              "Sentinel-1": ["s1_vv", "s1_vh", "s1_valid"],
              "MODIS snow cover": ["modis_sc", "modis_valid_frac"],
              "Weather": ["tmean", "pdd", "cum_pdd", "pr", "cum_pr", "sf", "cum_sf", "srad"]}
MODES = ["all", "current", "history"]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    run = ROOT / "runs" / a.run
    ck = torch.load(run / "best.pt", map_location="cuda", weights_only=False)
    td.NORM = ck["args"].get("norm", "v1")
    model = build_model(len(CHANNELS), ck["args"], keep=ck.get("keep")).cuda()
    model.load_state_dict(ck["model"]); model.eval()
    ds = TemporalCubes(a.split, "grid")
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, drop_last=True, num_workers=8,
                                         worker_init_fn=worker_init, generator=torch.Generator().manual_seed(0))
    idx = {k: [CHANNELS.index(c) for c in v] for k, v in CATEGORIES.items()}
    se = {(k, m): 0.0 for k in CATEGORIES for m in MODES}
    se_base, n = 0.0, 0

    def sq(xp, sel):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xp).float().clamp(0, 1)
        return (((pred - y) * SD_MAX) ** 2)[sel].sum().item()

    for i, b in enumerate(loader):
        if i % 10 == 0:
            print(f"batch {i}/{len(loader)}", flush=True)
        x, y, mask = b["x"].cuda(), b["y"].cuda(), b["mask"].cuda()
        n += mask.sum().item()
        se_base += sq(x, mask)
        xr = x.roll(1, 0)
        steps = torch.nonzero(mask.flatten(2).any(2).any(0)).flatten().tolist()     # flight steps in this batch
        for k, ch in idx.items():
            xp = x.clone(); xp[:, :, ch] = xr[:, :, ch]
            se[(k, "all")] += sq(xp, mask)
            for s in steps:
                sel = torch.zeros_like(mask); sel[:, s] = mask[:, s]
                xp = x.clone(); xp[:, s, ch] = xr[:, s, ch]
                se[(k, "current")] += sq(xp, sel)
                if s > 0:
                    xp = x.clone(); xp[:, :s, ch] = xr[:, :s, ch]
                    se[(k, "history")] += sq(xp, sel)
                else:
                    se[(k, "history")] += sq(x, sel)
    base = (se_base / n) ** 0.5
    out = {k: {m: (se[(k, m)] / n) ** 0.5 for m in MODES} for k in CATEGORIES}
    print(f"{a.run}: {a.split} RMSE {base:.3f} m on {int(n)} pixels; increase when a category is swapped")
    print(f"  {'category':20s} {'all steps':>10s} {'current only':>13s} {'history only':>13s}")
    for k, v in out.items():
        print(f"  {k:20s} {v['all'] - base:+10.3f} {v['current'] - base:+13.3f} {v['history'] - base:+13.3f}")
    json.dump({"base": base, "permuted": out, "pixels": int(n)}, open(run / f"permutation_importance_time_{a.split}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
