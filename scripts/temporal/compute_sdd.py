#!/usr/bin/env python
"""
Median snow disappearance date (SDD) per tile from the daily MOD10A1 history, water years 2001-2015.

Definition (docs/decisions/snow-disappearance-date.md):
  1. A clear day is snow-covered if NDSI_Snow_Cover > 15 (NDSI > 0.15, as in Mirza et al., 2025),
     snow-free if 0-15. Cloud, night, no-decision and missing days are gaps. Pixels flagged as water
     on most days get no date.
  2. A gap counts as snow only if the clear observations on both sides of it show snow (the
     gap rule of Gagliano, 2026, doi:10.5281/zenodo.21783366); otherwise it is snow-free.
  3. SDD of a water year = the first snow-free day after the longest continuous snow-covered period,
     as day of water year (1 = Oct 1). A period reaching the end of the year gives the last day.
     A year with no snow-covered day gives 0.
  4. A pixel-year with fewer than MIN_CLEAR clear days is dropped. With at least MIN_YEARS years
     left: median and NMAD (1.4826 x median absolute deviation) of the yearly dates.
Also recorded: the gap (days without a clear observation) between the last snow observation of
the period and the next clear observation; rule 2 puts the date at the start of that gap.

One file per tile in <root>/sdd/<zone>_tile<id>.npz (500 m, 64 x 64, on the tile's grid):
sdd_median, sdd_nmad, gap_median (float32, NaN = missing), n_years (int8), sdd_yearly (int16, -1 = dropped).
Usage: python compute_sdd.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0")
SNOW_MIN, MIN_CLEAR, MIN_YEARS = 15, 30, 8
WATER = (237, 239)


def yearly_sdd(v):
    """v: (D, H, W) uint8 raw NDSI_Snow_Cover. Returns sdd (H, W) int16 (-1 = dropped), gap (H, W) float32."""
    D = v.shape[0]
    clear = v <= 100
    snow_obs = clear & (v > SNOW_MIN)
    idx = np.arange(D)[:, None, None]
    prev = np.maximum.accumulate(np.where(clear, idx, -1), 0)                      # last clear day at or before
    nxt = np.minimum.accumulate(np.where(clear, idx, D)[::-1], 0)[::-1]            # next clear day at or after
    take = lambda a, i: np.take_along_axis(a, np.clip(i, 0, D - 1), 0)
    snow = np.where(clear, snow_obs, (prev >= 0) & (nxt < D) & take(snow_obs, prev) & take(snow_obs, nxt))
    cur = np.zeros(v.shape[1:], np.int32); best = cur.copy(); end = np.full(v.shape[1:], -1, np.int32)
    for d in range(D):
        cur = (cur + 1) * snow[d]
        better = cur > best
        best = np.where(better, cur, best); end = np.where(better, d, end)
    sdd = np.where(best > 0, np.minimum(end + 2, D), 0)        # day after the last snow day, 1-based; capped at year end
    nxt_after = take(nxt, np.clip(end + 1, 0, D - 1)[None])[0]  # next clear day after the period's last day
    gap = np.where((best > 0) & (end + 1 < D), nxt_after - end - 1, np.nan).astype("float32")
    sdd = np.where(clear.sum(0) >= MIN_CLEAR, sdd, -1).astype("int16")
    return sdd, np.where(sdd >= 0, gap, np.nan)


def training_stats():
    """{"sdd_median": [mean, sd], "sdd_nmad": [mean, sd]} in days over the valid 500 m pixels of the training tiles."""
    names = np.load(ROOT / "index_train.npz")["names"]
    tiles = sorted({str(n).split("_", 1)[1].rsplit("_wy", 1)[0] for n in names})
    out = {}
    for k in ("sdd_median", "sdd_nmad"):
        v = np.concatenate([np.load(ROOT / "sdd" / f"{t}.npz")[k].ravel() for t in tiles])
        v = v[np.isfinite(v)]
        out[k] = [float(v.mean()), float(v.std())]
    return out


def main():
    src, out = ROOT / "modis_history", ROOT / "sdd"
    out.mkdir(exist_ok=True)
    tiles = sorted({f.name.rsplit("_wy", 1)[0] for f in src.glob("*.npz")})
    for t in tiles:
        files = sorted(src.glob(f"{t}_wy*.npz"))
        sdds, gaps, water = [], [], []
        for f in files:
            v = np.load(f)["ndsi"]
            s, g = yearly_sdd(v)
            sdds.append(s); gaps.append(g); water.append(np.isin(v, WATER).mean(0))
        y = np.stack(sdds).astype("float32"); y[y < 0] = np.nan
        n = np.isfinite(y).sum(0)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            med = np.nanmedian(y, 0)
            nmad = 1.4826 * np.nanmedian(np.abs(y - med), 0)
            gap = np.nanmedian(np.stack(gaps), 0)
        bad = (n < MIN_YEARS) | (np.mean(water, 0) > 0.5)
        med[bad] = np.nan; nmad[bad] = np.nan
        np.savez_compressed(out / f"{t}.npz", sdd_median=med.astype("float32"), sdd_nmad=nmad.astype("float32"),
                            gap_median=gap.astype("float32"), n_years=n.astype("int8"), sdd_yearly=np.stack(sdds),
                            years=np.array([int(f.stem.rsplit("_wy", 1)[1]) for f in files]))
    json.dump({"source": "MOD10A1 NDSI_Snow_Cover, water years 2001-2015", "snow_if_ndsi_snow_cover_above": SNOW_MIN,
               "min_clear_days_per_year": MIN_CLEAR, "min_years": MIN_YEARS, "units": "day of water year, 1 = Oct 1; 0 = no snow",
               "tiles": len(tiles)}, open(out / "definition.json", "w"), indent=1)
    print(f"SDD DONE: {len(tiles)} tiles -> {out}")


if __name__ == "__main__":
    main()
