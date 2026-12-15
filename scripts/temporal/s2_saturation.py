#!/usr/bin/env python
"""
How much Sentinel-2 snow signal does the loader's clip at reflectance 1.0 remove?

On a sample of training cubes, at lidar-labelled steps and pixels with valid Sentinel-2: share of
pixels at or above the clip limit per band, for snow-covered (lidar depth >= 0.01 m) and snow-free
pixels, and percentiles of the unclipped reflectance over snow. Reads only; prints only.
Usage: python s2_saturation.py [--cubes 80]
"""
import argparse

import numpy as np
import zarr

from temporal_dataset import I16_NODATA, ROOT, S2_BANDS, SCL_BAD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubes", type=int, default=80)
    a = ap.parse_args()
    paths = sorted((ROOT / "train").glob("*.zarr"))
    paths = [paths[i] for i in np.random.default_rng(0).choice(len(paths), min(a.cubes, len(paths)), replace=False)]
    snow, bare, depth = [], [], []
    for p in paths:
        g = zarr.open_consolidated(str(p), mode="r")
        if "s2" not in g:
            continue
        base = np.nan_to_num(g["s2_baseline"][:], nan=0)
        for f, st in enumerate(g["flight_step"][:]):
            st = int(st)
            sd = g["aso_sd"][f, ::4, ::4]
            dn = g["s2"][st, :, ::4, ::4].astype("float32")
            scl = g["s2_scl"][st, ::4, ::4]
            ok = (dn[0] > 0) & ~np.isin(scl, SCL_BAD) & (sd != I16_NODATA)
            if not ok.any():
                continue
            refl = (dn - (1000.0 if base[st] >= 4.0 else 0.0)) / 10000.0
            s = ok & (sd >= 1)
            snow.append(refl[:, s]); bare.append(refl[:, ok & (sd < 1)]); depth.append(sd[s] / 100.0)
    snow, bare, depth = np.concatenate(snow, 1), np.concatenate(bare, 1), np.concatenate(depth)
    print(f"{len(paths)} training cubes, labelled steps: {snow.shape[1]} snow pixels, {bare.shape[1]} snow-free pixels with valid Sentinel-2")
    print("\nband     share >= 1.0: snow / snow-free     unclipped reflectance over snow: p50   p90   p99   p99.9   max")
    for i, b in enumerate(S2_BANDS):
        q = np.percentile(snow[i], [50, 90, 99, 99.9])
        print(f"{b:8s}        {100 * (snow[i] >= 1).mean():5.1f}% / {100 * (bare[i] >= 1).mean():5.1f}%"
              f"                                      {q[0]:.2f}  {q[1]:.2f}  {q[2]:.2f}  {q[3]:.2f}   {snow[i].max():.2f}")
    vis = (snow[:3] >= 1).any(0)
    print(f"\nsnow pixels with at least one visible band at the limit: {100 * vis.mean():.1f}%;  all three: {100 * (snow[:3] >= 1).all(0).mean():.1f}%;  NIR: {100 * (snow[3] >= 1).mean():.1f}%")
    print("\nby lidar depth: share of snow pixels with a visible band at the limit")
    for lo, hi in ((0.01, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 12)):
        m = (depth >= lo) & (depth < hi)
        print(f"  {lo:>4}-{hi:<3} m  {100 * vis[m].mean():5.1f}%   ({m.sum()} pixels)")
    c = np.clip(snow, 0, 1)
    nd_raw = (snow[1] - snow[4]) / (snow[1] + snow[4] + 1e-6); nd_clip = (c[1] - c[4]) / (c[1] + c[4] + 1e-6)
    d = np.abs(nd_raw - nd_clip)[vis]
    print(f"\nNDSI change caused by the clip, on affected snow pixels: median {np.median(d):.3f}, 99th percentile {np.percentile(d, 99):.3f}")


if __name__ == "__main__":
    main()
