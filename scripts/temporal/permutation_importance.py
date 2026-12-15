#!/usr/bin/env python
"""
Permutation importance of input groups for a trained temporal model, on the validation crops.

For each group of input channels, the group's values are swapped between samples of a batch
(batches are drawn in shuffled order, so the swap partner is usually another tile or year) and the
validation RMSE at lidar pixels is recomputed. The increase over the unpermuted RMSE measures how
much the model relies on the group. Channels the model does not receive give exactly zero.

Usage: python permutation_importance.py --run m_snateng_tnat [--features]
"""
import argparse
import json

import numpy as np
import torch

import temporal_dataset as td
from temporal_dataset import CHANNELS, COARSE_CH, ROOT, S2_BANDS, SD_MAX, TemporalCubes, worker_init
from temporal_model import build_model

TERRAIN = ["slope", "northness", "eastness", "curvature", "tpi"]


def groups():
    g = {"Sentinel-1 snow-on": ["s1_vv", "s1_vh", "s1_valid"], "Sentinel-1 snow-off": ["s1_snowoff_vv", "s1_snowoff_vh"],
         "Sentinel-2 (all)": [f"s2_{b}" for b in S2_BANDS] + ["s2_ndsi", "s2_ndvi", "s2_valid"],
         "elevation": ["elevation"], "terrain derivatives": TERRAIN, "forest cover": ["fcf"], "day of water year": ["dowy"],
         "all Sentinel (1 and 2)": [c for c in CHANNELS if c.startswith(("s1_", "s2_"))]}
    for c in COARSE_CH:
        key = ("SNODAS" if c.startswith("snodas") else "season totals" if c.startswith("cum") else f"coarse: {c}")
        g.setdefault(key, []).append(c)
    g["all per-step weather"] = [c for c in COARSE_CH if not c.startswith(("snodas", "cum", "modis", "prism"))]
    return g


def categories():
    """Data-source categories (2026-11-28), matched as far as possible by CATEGORIES in
    permutation_importance_released.py. All channels of a category are swapped together."""
    return {"SNODAS": ["snodas_sd", "snodas_swe"],
            "Sentinel-2": [f"s2_{b}" for b in S2_BANDS] + ["s2_ndsi", "s2_ndvi", "s2_valid"],
            "Sentinel-1": ["s1_vv", "s1_vh", "s1_valid", "s1_snowoff_vv", "s1_snowoff_vh"],
            "Elevation": ["elevation"], "Terrain derivatives": TERRAIN, "Forest cover": ["fcf"],
            "Terrain and forest (all)": ["elevation"] + TERRAIN + ["fcf"],
            "MODIS snow history": ["sdd_median", "sdd_nmad", "modis_sc", "modis_valid_frac"],
            "Weather": ["tmean", "pdd", "cum_pdd", "pr", "cum_pr", "sf", "cum_sf", "srad", "prism"]}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--features", action="store_true", help="permute every input channel on its own, not groups")
    ap.add_argument("--categories", action="store_true", help="permute data-source categories (see categories())")
    a = ap.parse_args()
    run = ROOT / "runs" / a.run
    ck = torch.load(run / "best.pt", map_location="cuda")
    td.NORM = ck["args"].get("norm", "v1")  # input normalization scheme the model was trained with
    model = build_model(len(CHANNELS), ck["args"], keep=ck.get("keep")).cuda()
    model.load_state_dict(ck["model"]); model.eval()
    ds = TemporalCubes(a.split, "grid")
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, drop_last=True, num_workers=8,
                                         worker_init_fn=worker_init, generator=torch.Generator().manual_seed(0))
    G = categories() if a.categories else {c: [c] for c in CHANNELS if c != "dowy"} if a.features else groups()  # dowy is identical in every cube
    idx = {k: [CHANNELS.index(c) for c in v] for k, v in G.items()}
    se = {k: 0.0 for k in ["none"] + list(G)}
    n = 0
    for i, b in enumerate(loader):
        if i % 20 == 0:
            print(f"batch {i}/{len(loader)}", flush=True)
        x, y, mask = b["x"].cuda(), b["y"].cuda(), b["mask"].cuda()
        n += mask.sum().item()
        for k in se:
            xp = x
            if k != "none":
                xp = x.clone(); xp[:, :, idx[k]] = x.roll(1, 0)[:, :, idx[k]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xp).float().clamp(0, 1)
            se[k] += (((pred - y) * SD_MAX) ** 2)[mask].sum().item()
    rmse = {k: (v / n) ** 0.5 for k, v in se.items()}
    base = rmse.pop("none")
    print(f"{a.run}: {a.split} RMSE {base:.3f} m on {int(n)} pixels; RMSE after permuting each group (increase):")
    for k, v in sorted(rmse.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:.3f}  (+{v - base:.3f})   {', '.join(G[k])[:90]}")
    json.dump({"base": base, "permuted": rmse}, open(run / f"permutation_importance_{'categories_' if a.categories else 'features_' if a.features else ''}{a.split}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
