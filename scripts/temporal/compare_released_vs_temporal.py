#!/usr/bin/env python
"""
Released deep-snow model vs. a temporal model run on every test tile-flight present in both
data/test_tiles and the temporal_v0 test cubes, scored on the same pixels.

Same conventions as make_tile_comparison_figure_temporal.py: the recommended single released
model (deep_snow.resources.get_default_single_model_path, the default of the GitHub prediction
workflows; no bias correction) on 640 px test tiles; temporal prediction at the flight's step;
pixels where lidar is valid in both sources and the baseline's Sentinel-1/Sentinel-2 gap maps are
zero; each model is scored against the lidar on its own grid.

Rules changed 2026-11-28 to keep as much test data as possible:
- The 641 px test tile and the 640 px cube are aligned by a whole-pixel shift per axis (the grids
  differ by a fraction of a pixel, and for some tiles by more than half a pixel, which used to
  drop the tile-flight). The remaining misregistration is at most half a pixel (25 m).
- Tile-flights with fewer than 16384 valid pixels (the rule of the manuscript's test notebook) are
  no longer dropped. They are flagged (min16k = 0 in the flights table and in residuals.npz) and
  left out of the per-flight win counts only; --min-valid 16384 restores the old rule.
- Snow pixels are lidar depth > 0 (identical to >= 0.01 m: cube lidar is stored in whole cm).

Writes <run>/released_vs_temporal_flights.csv and <run>/released_vs_temporal_by_depth.csv.
Usage: python compare_released_vs_temporal.py --run run01
"""
import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import xarray as xr

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(REPO), str(REPO / "scripts" / "experiments")]
import deep_snow.dataset  # noqa: E402
import deep_snow.models  # noqa: E402
from deep_snow.resources import get_default_single_model_path  # noqa: E402
from train_common import INPUT_CHANNELS_BASE, SELECTED_CHANNELS_BASE  # noqa: E402
import temporal_dataset as td  # noqa: E402
from temporal_model import TemporalUNet, build_model  # noqa: E402

TEST_TILES_DIR = REPO / "data" / "test_tiles"
MIN_VALID = 16384  # per-flight statistics only (and pooled, if --min-valid is set to it)
DEPTH_BINS = [0, 0.01, 0.5, 1, 2, 3, 4, 6, 99]


def sums(pred, y):
    d = (pred - y).astype("float64")
    return dict(n=d.size, sd=d.sum(), sae=np.abs(d).sum(), se=(d ** 2).sum(), sy=float(y.sum()), sy2=float((y.astype("float64") ** 2).sum()))


def metrics(s):
    n = s["n"]
    var = s["sy2"] / n - (s["sy"] / n) ** 2
    return dict(rmse=(s["se"] / n) ** 0.5, bias=s["sd"] / n, mae=s["sae"] / n, r2=1 - (s["se"] / n) / var if var > 0 else float("nan"))


def add(a, b):
    return {k: a.get(k, 0) + b[k] for k in b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--min-valid", type=int, default=1, help="drop tile-flights with fewer valid pixels")
    a = ap.parse_args()
    run = td.ROOT / "runs" / a.run
    dev = "cuda"

    if (run / "xgb.json").exists():   # boosted-tree stand-in for the per-pixel network (train_xgb.py)
        from tree_model import TreeModel
        td.NORM = "v1"
        tmodel = TreeModel(run).to(dev).eval()
    else:
        ck = torch.load(run / "best.pt", map_location=dev, weights_only=False)
        td.NORM = ck["args"].get("norm", "v1")  # input normalization scheme the model was trained with
        tmodel = build_model(len(ck["channels"]), ck["args"], keep=ck.get("keep")).to(dev).eval()
        tmodel.load_state_dict(ck["model"])
    bmodels = []
    for mp in [get_default_single_model_path()]:
        m = deep_snow.models.ResDepth(n_input_channels=len(INPUT_CHANNELS_BASE), depth=5).to(dev)
        m.load_state_dict(torch.load(mp, weights_only=True)); m.eval(); bmodels.append(m)
    print(f"released baseline: single model {Path(get_default_single_model_path()).name}", flush=True)
    norm = deep_snow.dataset.norm_dict["aso_sd"]
    tmp_dir = Path(tempfile.mkdtemp(prefix="released_vs_temporal_"))

    td.CROP = td.TILE
    ds = td.TemporalCubes("test", "grid")
    rows, skipped = [], {"no test tile": 0, "few valid pixels": 0, "grid offset": 0}
    resid = {"released": [], "temporal": [], "lidar": [], "min16k": []}  # predicted - lidar, every compared pixel
    by_depth = {"released": [dict() for _ in DEPTH_BINS[:-1]], "temporal": [dict() for _ in DEPTH_BINS[:-1]]}
    for ci, path in enumerate(ds.paths):
        g = ds._group(ci)
        tile_id = path.name.split("_tile")[1].split("_")[0]
        names = [str(n) for n in g["flight_name"][:]]
        todo = [(f, n) for f, n in enumerate(names) if (TEST_TILES_DIR / f"{n}_tile{tile_id}.nc").exists()]
        skipped["no test tile"] += len(names) - len(todo)
        if not todo:
            continue
        x, _, _ = ds.load_crop(ci, 0, 0)
        if hasattr(tmodel, "steps"):   # tree model: predict only the steps that are scored
            tmodel.steps = {int(s) for f, _ in todo for s in [g["flight_step"][f]] if 0 <= s < td.T}
        pred_all = np.zeros((td.T, td.TILE, td.TILE), "float32")
        for wy, qy in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
            for wx, qx in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    p = tmodel(x[None, :, :, wy, wx].to(dev))[0].float().clamp(0, 1).cpu().numpy()
                pred_all[:, qy, qx] = p[:, qy.start - wy.start:qy.stop - wy.start, qx.start - wx.start:qx.stop - wx.start]
        pred_all *= td.SD_MAX
        yt, xt, steps, in_v4 = g["y"][:], g["x"][:], g["flight_step"][:], g["flight_in_v4"][:]
        aso_cube = g["aso_sd"][:]
        for f, name in todo:
            raw = xr.open_dataset(TEST_TILES_DIR / f"{name}_tile{tile_id}.nc")
            # whole-pixel shift that best aligns the test tile with the cube: test index i <-> cube index i - k
            kx = int(round((xt[0] - float(raw.x.values[0])) / float(raw.x.values[1] - raw.x.values[0])))
            ky = int(round((yt[0] - float(raw.y.values[0])) / float(raw.y.values[1] - raw.y.values[0])))
            sx, sy = max(kx, 0), max(ky, 0)          # start of the 640 px window in the test tile
            if abs(kx) > 1 or abs(ky) > 1 or sx + 640 > raw.sizes["x"] or sy + 640 > raw.sizes["y"] or not (0 <= steps[f] < td.T):
                skipped["grid offset"] += 1; raw.close(); continue
            cropped = raw.isel(x=slice(sx, sx + 640), y=slice(sy, sy + 640)).load(); raw.close()
            cx, cy = sx - kx, sy - ky                # cube index of the window's first pixel (0 or 1)
            nx, ny = 640 - cx, 640 - cy
            offset = max(float(np.abs(cropped.x.values[:nx] - xt[cx:]).max()), float(np.abs(cropped.y.values[:ny] - yt[cy:]).max()))
            assert offset <= 25.01, offset
            # cube fields on the window's grid (NaN where the window leaves the cube)
            def on_window(arr):
                out = np.full((640, 640), np.nan, "float32"); out[:ny, :nx] = arr[cy:, cx:]; return out
            aso_t = on_window(np.where(aso_cube[f] == td.I16_NODATA, np.nan, aso_cube[f] * 0.01))
            valid = ((cropped["aso_gap_map"] + cropped["rtc_gap_map"] + cropped["s2_gap_map"]).values == 0) & np.isfinite(aso_t)
            if valid.sum() < a.min_valid:
                skipped["few valid pixels"] += 1; cropped.close(); continue
            tmp = tmp_dir / f"{name}_tile{tile_id}.nc"
            cropped.to_netcdf(tmp); cropped.close()
            bds = deep_snow.dataset.Datasetv2([str(tmp)], SELECTED_CHANNELS_BASE, norm=True, augment=False, cache_data=False)
            data = {k: t[None] for k, t in zip(SELECTED_CHANNELS_BASE, bds[0])}
            inputs = torch.cat([data[c] for c in INPUT_CHANNELS_BASE], dim=1).to(dev)
            with torch.no_grad():
                preds = [deep_snow.dataset.undo_norm(m(inputs), norm).cpu().squeeze().numpy() for m in bmodels]
            pred_b = np.clip(np.median(preds, 0), 0, None)[valid]
            aso_b = deep_snow.dataset.undo_norm(data["aso_sd"], norm).squeeze().numpy()[valid]
            tmp.unlink()
            pred_t, y_t = on_window(pred_all[steps[f]])[valid], aso_t[valid].astype("float32")

            resid["released"].append((pred_b - aso_b).astype("float32")); resid["temporal"].append(pred_t - y_t); resid["lidar"].append(y_t)
            resid["min16k"].append(np.full(y_t.size, valid.sum() >= MIN_VALID))
            sb, st = sums(pred_b, aso_b), sums(pred_t, y_t)
            r = dict(cube=path.name[:-5], flight=name, tile=tile_id, step=int(steps[f]), in_v4=int(in_v4[f]),
                     n=int(valid.sum()), min16k=int(valid.sum() >= MIN_VALID), mean_depth=float(y_t.mean()), grid_offset_m=round(offset, 1))
            r.update({"released_" + k: v for k, v in {**sb, **metrics(sb)}.items()})
            r.update({"temporal_" + k: v for k, v in {**st, **metrics(st)}.items()})
            rows.append(r)
            for i in range(len(DEPTH_BINS) - 1):
                for key, pred, y in (("released", pred_b, aso_b), ("temporal", pred_t, y_t)):
                    sel = (y >= DEPTH_BINS[i]) & (y < DEPTH_BINS[i + 1])
                    if sel.any():
                        by_depth[key][i] = add(by_depth[key][i], sums(pred[sel], y[sel]))
        print(f"  {ci + 1}/{len(ds.paths)} {path.name}: {len(rows)} tile-flights so far", flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    with open(run / "released_vs_temporal_flights.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n{len(rows)} tile-flights compared; skipped {skipped}")
    for label, sel in (("all compared", rows), ("at least 16384 valid pixels (manuscript rule)", [r for r in rows if r["min16k"]])):
        print(f"\n{label}: {len(sel)} tile-flights, {sum(r['n'] for r in sel) / 1e6:.1f} M px")
        for key in ("released", "temporal"):
            tot = {}
            for r in sel:
                tot = add(tot, {k: r[f"{key}_{k}"] for k in ("n", "sd", "sae", "se", "sy", "sy2")})
            m = metrics(tot)
            print(f"  {key:9s} RMSE {m['rmse']:.3f}  MAE {m['mae']:.3f}  bias {m['bias']:+.3f}  R2 {m['r2']:.3f}")
    big = [r for r in rows if r["min16k"]]
    wins = sum(r["temporal_rmse"] < r["released_rmse"] for r in big)
    print(f"\ntemporal has lower RMSE on {wins} of {len(big)} tile-flights; lower MAE on "
          f"{sum(r['temporal_mae'] < r['released_mae'] for r in big)} (tile-flights with at least {MIN_VALID} valid pixels)")
    print("\nby lidar depth (m):   share    released bias / RMSE     temporal bias / RMSE")
    total = sum(s.get("n", 0) for s in by_depth["temporal"])
    out = []
    for i in range(len(DEPTH_BINS) - 1):
        b, t = by_depth["released"][i], by_depth["temporal"][i]
        if not t:
            continue
        mb, mt = metrics(b), metrics(t)
        lab = f"{DEPTH_BINS[i]:g}-{DEPTH_BINS[i + 1]:g}"
        print(f"  {lab:10s} {t['n'] / total:8.1%}    {mb['bias']:+.3f} / {mb['rmse']:.3f}           {mt['bias']:+.3f} / {mt['rmse']:.3f}")
        out.append(dict(depth_bin=lab, share=t["n"] / total, released_bias=mb["bias"], released_rmse=mb["rmse"],
                        temporal_bias=mt["bias"], temporal_rmse=mt["rmse"]))
    with open(run / "released_vs_temporal_by_depth.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("\nby site (tile-flights, pooled RMSE released / temporal, bias released / temporal):")
    sites = {}
    for r in rows:
        sites.setdefault(r["cube"].split("_")[0], []).append(r)
    for site, sel in sorted(sites.items()):
        res = {}
        for key in ("released", "temporal"):
            tot = {}
            for r in sel:
                tot = add(tot, {k: r[f"{key}_{k}"] for k in ("n", "sd", "sae", "se", "sy", "sy2")})
            res[key] = metrics(tot)
        print(f"  {site:28s} {len(sel):3d}   {res['released']['rmse']:.3f} / {res['temporal']['rmse']:.3f}   "
              f"{res['released']['bias']:+.3f} / {res['temporal']['bias']:+.3f}")

    # Robust statistics of residuals (predicted - lidar). Snow-free pixels predicted as snow-free give
    # residuals of exactly zero (about a quarter of all pixels), which pins the all-pixel median to 0,
    # so the statistics are also given for pixels where the lidar shows snow.
    resid = {k: np.concatenate(v) for k, v in resid.items()}
    np.savez(run / "residuals.npz", **{k: v.astype("bool" if k == "min16k" else "float16") for k, v in resid.items()})
    for label, sel in (("all compared pixels", slice(None)), ("pixels with lidar depth > 0 m", resid["lidar"] > 0),
                       ("pixels with lidar depth > 0 m, tile-flights with at least 16384 valid pixels", (resid["lidar"] > 0) & resid["min16k"])):
        print(f"\nrobust statistics of residuals (predicted - lidar), {label}: median / NMAD")
        for key in ("released", "temporal"):
            r = resid[key][sel]
            med = float(np.median(r))
            print(f"  {key:9s} median {med:+.3f}  NMAD {1.4826 * float(np.median(np.abs(r - med))):.3f}")


if __name__ == "__main__":
    main()
