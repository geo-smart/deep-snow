#!/usr/bin/env python
"""
Per-pixel table of a temporal model's errors on the validation cubes, with the variables used in
the error analysis. Every second pixel in each direction, at every lidar flight of every cube.

Writes <run>/val_pixels.npz with one row per sampled pixel that has a lidar value:
  pred, lidar (m); elevation (m), slope (deg), aspect (deg), fcf; s2_clear, s1_valid at the flight's
  step (0/1); s2_steps_since_clear (14-day steps back to the last clear Sentinel-2 pixel, 99 = none
  yet); d_s2, d_s1 (image date minus flight date, days; NaN if no image); d_center (step centre
  minus flight date, days); month, year, step, dowy of the flight; sdd_median (day of water year,
  NaN = no MODIS history); tf (index into the list of tile-flights, saved as 'tile_flights').
Usage: python predict_validation_table.py --run c1_full_nosnodas
"""
import argparse

import numpy as np
import pandas as pd
import torch
import xarray as xr

import temporal_dataset as td
from temporal_model import build_model

S = 2  # pixel stride


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    run = td.ROOT / "runs" / a.run
    ck = torch.load(run / "best.pt", map_location="cuda", weights_only=False)
    td.NORM = ck["args"].get("norm", "v1")
    model = build_model(len(ck["channels"]), ck["args"], keep=ck.get("keep")).cuda().eval()
    model.load_state_dict(ck["model"])
    td.CROP = td.TILE
    ds = td.TemporalCubes(a.split, "grid")
    i_s2, i_s1 = td.CHANNELS.index("s2_valid"), td.CHANNELS.index("s1_valid")
    cols, names = {}, []

    def add(k, v):
        cols.setdefault(k, []).append(v)

    for ci, path in enumerate(ds.paths):
        g = ds._group(ci)
        x, _, _ = ds.load_crop(ci, 0, 0)
        pred = np.zeros((td.T, td.TILE, td.TILE), "float32")
        for wy, qy in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
            for wx, qx in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    p = model(x[None, :, :, wy, wx].cuda())[0].float().clamp(0, 1).cpu().numpy()
                pred[:, qy, qx] = p[:, qy.start - wy.start:qy.stop - wy.start, qx.start - wx.start:qx.stop - wx.start]
        pred *= td.SD_MAX
        s2 = x[:, i_s2].numpy()[:, ::S, ::S] > 0.5
        s1 = x[:, i_s1].numpy()[:, ::S, ::S] > 0.5
        since = np.full(s2.shape, 99, "int8"); last = np.full(s2.shape[1:], 99, "int16")
        for t in range(td.T):
            last = np.where(s2[t], 0, np.minimum(last + 1, 99)); since[t] = last
        xs = xr.open_zarr(path)
        nat = pd.DatetimeIndex([pd.NaT] * td.T)  # cubes without a sensor carry no dates for it
        fdates, ctr = pd.DatetimeIndex(xs.flight_date.values), pd.DatetimeIndex(xs.step_center.values)
        s2d = pd.DatetimeIndex(xs.s2_date.values) if "s2_date" in xs.variables else nat
        s1d = pd.DatetimeIndex(xs.s1_date.values) if "s1_date" in xs.variables else nat
        static = {k: g[k][::S, ::S].astype("float32") for k in ("elevation", "slope", "aspect", "fcf")}
        z = np.load(td.ROOT / "sdd" / (path.name.split("_", 1)[1].rsplit("_wy", 1)[0] + ".npz"))["sdd_median"]
        sdd = np.repeat(np.repeat(z, 10, 0), 10, 1)[::S, ::S]
        aso = g["aso_sd"][:]; fnames = [str(n) for n in g["flight_name"][:]]
        for f, st in enumerate(g["flight_step"][:]):
            st = int(st)
            if not 0 <= st < td.T:
                continue
            a_ = aso[f][::S, ::S]; ok = a_ != td.I16_NODATA
            if ok.sum() == 0:
                continue
            n = int(ok.sum()); fd = fdates[f]
            days = lambda d: float((d - fd).days) if pd.notna(d) else np.nan
            add("pred", pred[st][::S, ::S][ok]); add("lidar", a_[ok] * 0.01)
            for k, v in static.items():
                add(k, v[ok])
            add("sdd_median", sdd[ok]); add("s2_clear", s2[st][ok]); add("s1_valid", s1[st][ok]); add("s2_steps_since_clear", since[st][ok])
            for k, v in (("d_s2", days(s2d[st])), ("d_s1", days(s1d[st])), ("d_center", days(ctr[st])), ("month", fd.month), ("year", fd.year),
                         ("step", st), ("dowy", (fd - pd.Timestamp(fd.year - (fd.month < 10), 10, 1)).days), ("tf", len(names))):
                add(k, np.full(n, v, "float32"))
            names.append(f"{path.name[:-5]}|{fnames[f]}")
        print(f"{ci + 1}/{len(ds.paths)} {path.name}", flush=True)
    out = {k: np.concatenate(v).astype("float32") for k, v in cols.items()}
    np.savez_compressed(run / f"{a.split}_pixels.npz", tile_flights=np.array(names), **out)
    r = out["pred"] - out["lidar"]; s = out["lidar"] >= 0.01; m = np.median(r[s])
    print(f"{a.run} {a.split}: {len(r)} pixels, {len(names)} tile-flights; snow pixels: median(pred - lidar) {m:+.3f}, NMAD {1.4826 * np.median(np.abs(r[s] - m)):.3f}")
    print("VAL TABLE DONE")


if __name__ == "__main__":
    main()
