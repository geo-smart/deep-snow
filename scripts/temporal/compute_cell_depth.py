#!/usr/bin/env python
"""
Mean lidar depth of every labelled (flight, 1 km cell) pair of a split, for deep-snow crop sampling.

Writes <root>/index_<split>_depth.npz with `depth` (m), aligned row for row with `cells` in
index_<split>.npz. The mean is over the valid 50 m lidar pixels of the cell at that flight.

Usage: python compute_cell_depth.py [--split train]
"""
import argparse

import numpy as np
import zarr

from temporal_dataset import CF, I16_NODATA, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    idx = np.load(ROOT / f"index_{a.split}.npz")
    cells, depth = idx["cells"], np.full(len(idx["cells"]), np.nan, "float32")
    for ci, name in enumerate(idx["names"]):
        aso = zarr.open_consolidated(str(ROOT / a.split / name), mode="r")["aso_sd"][:]  # (F, 640, 640), cm
        v = aso != I16_NODATA
        f, n = aso.shape[0], aso.shape[1] // CF
        s = np.where(v, aso * 0.01, 0).reshape(f, n, CF, n, CF).sum((2, 4))
        c = v.reshape(f, n, CF, n, CF).sum((2, 4))
        rows = np.flatnonzero(cells[:, 0] == ci)
        _, fi, cy, cx = cells[rows].T
        depth[rows] = s[fi, cy, cx] / np.maximum(c[fi, cy, cx], 1)
        assert (c[fi, cy, cx] > 0).all(), name
    np.savez(ROOT / f"index_{a.split}_depth.npz", depth=depth)
    q = np.percentile(depth, [50, 75, 90, 95, 99])
    print(f"{a.split}: {len(depth)} labelled (flight, cell) pairs; mean depth percentiles 50/75/90/95/99: "
          + " / ".join(f"{x:.2f}" for x in q) + " m")
    print(f"share of summed depth held by the top 10% of cells: {depth[depth >= q[2]].sum() / depth.sum():.2f}")


if __name__ == "__main__":
    main()
