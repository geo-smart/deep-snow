"""Append PRISM 1991-2020 precipitation normals (800 m) to every temporal_v0 cube.

Adds two static variables on the 1 km coarse grid (bilinear from ~800 m):
  prism_ppt_monthly (month, yc, xc)  uint16 mm, month = 1..12 (calendar month)
  prism_ppt_annual  (yc, xc)         uint16 mm
Nodata is 65535. Existing variables are not touched; rerunning overwrites only these two.

Usage: python add_prism.py [--root DATA_ROOT] [--prism PRISM_DIR] [--only NAME_SUBSTRING]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from numcodecs import Blosc
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

NODATA = 65535
ROOT = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0")
PRISM = Path("/mnt/storage/brencher/repos/deep-snow/data/prism_normals_800m/zips")


def prism_path(prism_dir, month):
    tag = "2020" if month is None else f"2020{month:02d}"
    name = f"prism_ppt_us_30s_{tag}_avg_30y"
    return f"/vsizip/{prism_dir / (name + '.zip')}/{name}.tif"


def warp_to_grid(src, xc, yc, crs_wkt):
    """Bilinear reprojection of an open rasterio dataset onto the cube's coarse grid."""
    dx = float(abs(xc[1] - xc[0]))
    dy = float(abs(yc[1] - yc[0]))
    assert yc[0] > yc[-1] and xc[0] < xc[-1], "expected north-up coarse grid"
    transform = from_origin(float(xc[0]) - dx / 2, float(yc[0]) + dy / 2, dx, dy)
    out = np.full((len(yc), len(xc)), np.nan, "float32")
    reproject(
        rasterio.band(src, 1), out,
        dst_transform=transform, dst_crs=crs_wkt, dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return out


def to_u16(a):
    return np.where(np.isfinite(a) & (a >= 0), np.clip(np.round(a), 0, NODATA - 1), NODATA).astype("uint16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--prism", type=Path, default=PRISM)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    stores = sorted(p for s in ("train", "val", "test") for p in (args.root / s).glob("*.zarr"))
    if args.only:
        stores = [p for p in stores if args.only in p.name]
    print(f"{len(stores)} cubes", flush=True)

    srcs = {m: rasterio.open(prism_path(args.prism, m)) for m in [None] + list(range(1, 13))}
    comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
    cache = {}  # same tile in different water years shares a grid
    bad = []
    for i, store in enumerate(stores):
        try:
            ds = xr.open_zarr(store, mask_and_scale=False, decode_times=False)
            xc, yc, crs_wkt = ds.xc.values, ds.yc.values, ds.attrs["crs_wkt"]
            root_attrs = dict(ds.attrs)  # to_zarr(mode="a") replaces the store's root attrs, so carry them over
            ds.close()
            key = (float(xc[0]), float(yc[0]), crs_wkt)
            if key not in cache:
                monthly = np.stack([warp_to_grid(srcs[m], xc, yc, crs_wkt) for m in range(1, 13)])
                annual = warp_to_grid(srcs[None], xc, yc, crs_wkt)
                cache[key] = (to_u16(monthly), to_u16(annual))
            monthly, annual = cache[key]
            attrs = dict(units="mm", nodata=NODATA, source="PRISM 1991-2020 normals, 800 m, bilinear to 1 km")
            out = xr.Dataset(
                {
                    "prism_ppt_monthly": (("month", "yc", "xc"), monthly, attrs),
                    "prism_ppt_annual": (("yc", "xc"), annual, attrs),
                },
                coords={"month": np.arange(1, 13, dtype="int8"), "yc": yc, "xc": xc},
                attrs=root_attrs,
            )
            enc = {
                "prism_ppt_monthly": dict(compressor=comp, chunks=monthly.shape),
                "prism_ppt_annual": dict(compressor=comp, chunks=annual.shape),
            }
            out.drop_vars(["yc", "xc"]).to_zarr(store, mode="a", encoding=enc, consolidated=True)
            if (monthly == NODATA).any() or (annual == NODATA).any():
                bad.append(store.name)
        except Exception as e:  # keep going, report at the end
            bad.append(f"{store.name}: {type(e).__name__}: {e}")
        if (i + 1) % 50 == 0 or i + 1 == len(stores):
            print(f"  {i + 1}/{len(stores)}", flush=True)
    print(f"FINISHED, {len(bad)} with nodata or errors", flush=True)
    for b in bad:
        print("  ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
