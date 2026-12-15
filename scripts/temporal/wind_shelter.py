#!/usr/bin/env python
"""
Terrain wind-shelter index Sx (Winstral, Elder and Davis, 2002, J. Hydrometeorology 3, 524-538).

For a pixel and a wind direction A (the direction the wind comes FROM, degrees clockwise from
north), Sx is the largest upward angle from the pixel to any terrain along the upwind line, out to
a search distance dmax:  Sx = max_k atan((z_upwind(k) - z) / distance(k)).  Positive: sheltered
(higher ground upwind). Negative: exposed. As in the paper, the value is averaged over a 30-degree
fan of directions (A - 15 ... A + 15 in 5-degree steps). Upwind points beyond the array edge are
ignored; a pixel with no upwind point inside the array gets NaN.
"""
import numpy as np
from scipy.ndimage import map_coordinates

DIRS = (0, 45, 90, 135, 180, 225, 270, 315)   # N, NE, E, SE, S, SW, W, NW
DMAX = (300, 1500)                             # search distances, m


def sx(elev, res=50.0, dirs=DIRS, dmax=DMAX, fan=range(-15, 16, 5)):
    """elev: (H, W) metres, row 0 = north. Returns (len(dirs), len(dmax), H, W) float32, degrees."""
    z = np.asarray(elev, "float64")
    zf = np.where(np.isfinite(z), z, np.nanmean(z))
    H, W = z.shape
    rr, cc = np.mgrid[0:H, 0:W].astype("float64")
    ks = np.arange(1, int(max(dmax) / res) + 1)
    out = np.zeros((len(dirs), len(dmax), H, W), "float64")
    for i, A in enumerate(dirs):
        for off in fan:
            a = np.deg2rad(A + off)
            best = np.full((H, W), -np.inf)
            for k in ks:
                r, c = rr - np.cos(a) * k, cc + np.sin(a) * k        # one grid step per k, towards the wind
                inside = (r >= 0) & (r <= H - 1) & (c >= 0) & (c <= W - 1)
                zu = map_coordinates(zf, [r, c], order=1, mode="nearest")
                ang = np.where(inside, np.degrees(np.arctan((zu - zf) / (k * res))), -np.inf)
                best = np.maximum(best, ang)
                for j, d in enumerate(dmax):
                    if k == int(d / res):
                        out[i, j] += np.where(np.isfinite(best), best, np.nan)
        out[i] /= len(list(fan))
    out[:, :, ~np.isfinite(z)] = np.nan
    return out.astype("float32")


if __name__ == "__main__":  # self-test on a synthetic ridge running north-south
    x = np.arange(200)
    ridge = np.tile(300 * np.exp(-((x - 100) / 10.0) ** 2), (200, 1))
    s = sx(ridge)
    print("wind from W (270): Sx just east of the ridge (lee) %.1f deg, just west (windward) %.1f deg" % (s[6, 0, 100, 106], s[6, 0, 100, 94]))
    print("wind from E (90):  Sx just east of the ridge %.1f deg, just west %.1f deg" % (s[2, 0, 100, 106], s[2, 0, 100, 94]))
