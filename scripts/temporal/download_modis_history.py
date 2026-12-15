"""Download the daily Terra MOD10A1 NDSI snow cover history needed for the snow disappearance
date climatology: every unique tile, water years 2001-2015 (all before the first lidar flight).

One file per (tile, water year) in <root>/modis_history/: <zone>_<tile_id>_wy<yyyy>.npz with
  ndsi (365 or 366, 64, 64) uint8  raw NDSI_Snow_Cover at 500 m on the tile's UTM grid
                                   (0-100 valid, >100 flags, 255 also used for days with no granule)
  day  (n,) days since Oct 1
Raw values are kept so the disappearance-date definition can be chosen afterwards.
Resumable: existing files are skipped.  Usage: python download_modis_history.py [--workers 5]
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_tile_year import GeoBox, make_grids, retry, search, template  # noqa: E402

ROOT = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0")
OUT = ROOT / "modis_history"
YEARS = range(2001, 2016)


def tiles():
    """Unique (zone, tile_id, epsg, bounds) among the tile-years that have a cube."""
    seen = {}
    for e in json.load(open(ROOT / "manifest.json")):
        if (ROOT / e["split"] / f"{e['name']}.zarr").exists():
            seen[(e["zone"], e["tile_id"])] = (e["zone"], e["tile_id"], e["epsg"], tuple(e["bounds"]))
    return sorted(seen.values())


def one(task):
    import odc.stac

    zone, tile_id, epsg, bounds, wy = task
    out = OUT / f"utm{zone}n_tile{tile_id}_wy{wy}.npz"
    if out.exists():
        return "skip"
    t0 = time.time()
    try:
        fine, _ = make_grids(bounds, epsg)
        bbox_ll = list(template(fine).rio.transform_bounds("EPSG:4326"))
        dates = pd.date_range(f"{wy - 1}-10-01", f"{wy}-09-30", freq="D")
        items = search(["modis-10A1-061"], bbox_ll, f"{dates[0]:%Y-%m-%d}/{dates[-1]:%Y-%m-%d}")
        items = [i for i in items if i.id.startswith("MOD10A1")]
        b = fine.boundingbox
        gb500 = GeoBox.from_bbox((b.left, b.bottom, b.right, b.top), crs=fine.crs, resolution=500, tight=True)

        def _load():
            ds = odc.stac.load(items, bands=["NDSI_Snow_Cover"], geobox=gb500, groupby="solar_day",
                               chunks={"x": 64, "y": 64}, resampling="nearest", fail_on_error=False)
            return ds.compute(scheduler="threads", num_workers=8)

        ds = retry(_load, label="MODIS load")
        arr = np.full((len(dates), 64, 64), 255, "uint8")
        idx = dates.get_indexer(pd.DatetimeIndex(ds.time.values).normalize())
        good = idx >= 0
        arr[idx[good]] = ds.NDSI_Snow_Cover.values[good].astype("uint8")
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ndsi=arr, day=np.arange(len(dates), dtype="int16"))
        tmp.rename(out)
        return f"ok {out.name} items={len(items)} days={int(good.sum())} valid={float((arr <= 100).mean()):.2f} {time.time() - t0:.0f}s"
    except Exception as exc:
        return f"FAIL {out.name} {type(exc).__name__}: {str(exc)[:200]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    tasks = [(z, t, e, b, wy) for (z, t, e, b) in tiles() for wy in YEARS][: a.limit]
    print(f"{len(tasks)} tile-years", flush=True)
    n = {"ok": 0, "skip": 0, "FAIL": 0}
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=20) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks)):
            n[r.split()[0]] += 1
            if not r.startswith("skip") and (r.startswith("FAIL") or i % 20 == 0):
                print(f"[{time.strftime('%m-%d %H:%M:%S')}] {i + 1}/{len(tasks)} {r} | {n} | {(time.time() - t0) / 3600:.2f} h", flush=True)
    print(f"FINISHED {n}", flush=True)


if __name__ == "__main__":
    main()
