#!/usr/bin/env python
"""
Season time series of area-mean snow depth on test tiles: temporal model (all 22 steps),
airborne lidar (flight dates) and the released deep-snow ensemble (flight dates;
it is a single-date model and its inputs exist only for flight dates).

All series are averaged over one fixed set of pixels per tile-year so they are comparable.
That set starts from the flight with the largest valid footprint (lidar valid and the released
model's Sentinel-1/Sentinel-2 gap maps clear), keeps the flights whose footprint covers at least
80% of it, and takes the pixels common to all kept flights. Other flights are not plotted.

Usage: python make_timeseries_figure.py --run run01 --out OUT.png CUBE [CUBE ...]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import zarr

sys.path.insert(0, str(Path(__file__).parent))
import temporal_dataset as td  # noqa: E402
from temporal_model import TemporalUNet, build_model  # noqa: E402
from make_tile_comparison_figure_temporal import TEST_TILES_DIR, baseline_predict  # noqa: E402
import deep_snow.models  # noqa: E402
from deep_snow.dataset import norm_dict  # noqa: E402
from deep_snow.resources import get_default_single_model_path  # noqa: E402
from deep_snow.utils import calc_dowy  # noqa: E402
from train_common import INPUT_CHANNELS_BASE  # noqa: E402

C_TEMPORAL, C_RELEASED, C_SNODAS, C_LIDAR = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def temporal_all_steps(model, cube_path):
    ds = td.TemporalCubes.__new__(td.TemporalCubes)
    ds.paths, ds._groups, ds._coarse = [cube_path], {}, {}
    x, _, _ = ds.load_crop(0, 0, 0)
    pred = np.zeros((td.T, td.TILE, td.TILE), "float32")
    for wy, qy in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
        for wx, qx in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(x[None, :, :, wy, wx].cuda())[0].float().clamp(0, 1).cpu().numpy()
            pred[:, qy, qx] = p[:, qy.start - wy.start:qy.stop - wy.start, qx.start - wx.start:qx.stop - wx.start]
    return pred * td.SD_MAX


def released_all_steps(g, models, wy):
    """Released ensemble run at every 14-day step from the cube's own data (median of the models, m).

    Inputs are built the way deep_snow.dataset.Datasetv2 builds them: raw Sentinel-2 values (no
    processing-baseline offset correction, as in the data the model was trained on), Sentinel-1
    cross-ratio change from the snow-off image, SNODAS depth on the bin-centre day, day of water
    year of the bin centre. Also returns, per step, a (640, 640) mask of pixels that have both
    Sentinel-1 and cloud-free Sentinel-2 at that step.
    """
    def mm(a, key):
        lo, hi = norm_dict[key] if isinstance(key, str) else key
        return np.clip(np.nan_to_num((a - lo) / (hi - lo), nan=0.0), 0, 1).astype("float32")

    def i16(name):
        a = g[name][:]
        return np.where(a == td.I16_NODATA, np.nan, a * 0.01).astype("float32")

    has_s1 = "s1_vv" in g and "s1_snowoff_vv" in g
    if has_s1:
        cr_on = i16("s1_vh") - i16("s1_vv")
        delta_cr = cr_on - (i16("s1_snowoff_vh") - i16("s1_snowoff_vv"))[None]
    else:
        delta_cr = np.full((td.T, td.TILE, td.TILE), np.nan, "float32")
    s2 = g["s2"][:].astype("float32")  # (T, 6, H, W): B02 B03 B04 B08 B11 B12, raw values
    blue, green, swir1 = s2[:, 0], s2[:, 1], s2[:, 4]
    with np.errstate(all="ignore"):
        ndsi = np.nan_to_num((green - swir1) / (green + swir1), nan=0.0)
    scl = g["s2_scl"][:]
    ok = np.isfinite(delta_cr) & (s2[:, 0] > 0) & ~np.isin(scl, td.SCL_BAD)
    sd = g["snodas_sd"][:]
    sd = np.where(sd == td.I16_NODATA, np.nan, sd * 0.001).astype("float32")
    static = {k: g[k][:] for k in ("elevation", "slope", "curvature", "aspect", "fcf")}
    out = np.zeros((td.T, td.TILE, td.TILE), "float32")
    t0 = pd.Timestamp(f"{wy - 1}-10-01")
    for k in range(td.T):
        day = 14 * k + 7
        sd_k = torch.from_numpy(np.nan_to_num(sd[day]))[None, None]
        sd_k = torch.nn.functional.interpolate(sd_k, scale_factor=td.CF, mode="bilinear", align_corners=False)[0, 0].numpy()
        dowy = calc_dowy((t0 + pd.Timedelta(days=day)).dayofyear)
        ch = {
            "snodas_sd": mm(sd_k, "snodas_sd"), "blue": mm(blue[k], "blue"), "swir1": mm(swir1[k], "swir1"),
            "ndsi": mm(ndsi[k], (-1, 1)), "elevation": mm(static["elevation"], "elevation"),
            "northness": mm(np.cos(np.deg2rad(static["aspect"])), (-1, 1)), "slope": mm(static["slope"], "slope"),
            "curvature": mm(static["curvature"], "curvature"),
            "dowy": np.full((td.TILE, td.TILE), np.clip(dowy / 365, 0, 1), "float32"),
            "delta_cr": mm(delta_cr[k], "delta_cr"), "fcf": np.nan_to_num(static["fcf"]).astype("float32"),
        }
        x = torch.from_numpy(np.stack([ch[c] for c in INPUT_CHANNELS_BASE]))[None].cuda()
        with torch.no_grad():
            preds = [m(x).squeeze().cpu().numpy() * norm_dict["aso_sd"][1] for m in models]
        out[k] = np.clip(np.median(preds, 0), 0, None)
    return out, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("cubes", nargs="+")
    a = ap.parse_args()

    ck = torch.load(td.ROOT / "runs" / a.run / "best.pt", map_location="cuda", weights_only=False)
    td.NORM = ck["args"].get("norm", "v1")  # input normalization scheme the model was trained with
    model = build_model(len(ck["channels"]), ck["args"], keep=ck.get("keep")).cuda().eval()
    model.load_state_dict(ck["model"])
    td.CROP = td.TILE
    bmodels = []
    for mp in [get_default_single_model_path()]:
        m = deep_snow.models.ResDepth(n_input_channels=len(INPUT_CHANNELS_BASE), depth=5).cuda()
        m.load_state_dict(torch.load(mp, weights_only=True)); m.eval(); bmodels.append(m)

    n = len(a.cubes)
    fig, axes = plt.subplots(n, 1, figsize=(9.5, 3.3 * n), squeeze=False, facecolor="#fcfcfb")
    for ax, cube in zip(axes[:, 0], a.cubes):
        cube_path = next(td.ROOT.glob(f"*/{cube}.zarr"))
        g = zarr.open_consolidated(str(cube_path), mode="r")
        wy = int(cube.split("_wy")[1])
        tile_id = cube.split("_tile")[1].split("_")[0]
        t0 = pd.Timestamp(f"{wy - 1}-10-01")
        names = [str(v) for v in g["flight_name"][:]]
        steps = g["flight_step"][:]
        aso = g["aso_sd"][:]

        # released-model prediction and footprint for every flight that has a test tile
        fl = {}
        for f, name in enumerate(names):
            if not (TEST_TILES_DIR / f"{name}_tile{tile_id}.nc").exists() or not (0 <= steps[f] < td.T):
                continue
            pred_b, aso_b, valid_b, _, _ = baseline_predict(name, tile_id)
            foot = valid_b & (aso[f] != td.I16_NODATA)
            fl[f] = dict(name=name, pred_b=pred_b, foot=foot, date=pd.Timestamp(name.split("_")[4]))
        anchor = max(fl, key=lambda f: fl[f]["foot"].sum())
        a0 = fl[anchor]["foot"]
        kept = [f for f in fl if (fl[f]["foot"] & a0).sum() >= 0.8 * a0.sum()]
        area = np.logical_and.reduce([fl[f]["foot"] for f in kept])

        pred_t = temporal_all_steps(model, cube_path)
        step_dates = [t0 + pd.Timedelta(days=14 * k + 7) for k in range(td.T)]
        temporal = pred_t[:, area].mean(1)
        sd = g["snodas_sd"][:]
        sd = np.where(sd == td.I16_NODATA, np.nan, sd * 0.001)
        sd_fine = sd.repeat(td.CF, 1).repeat(td.CF, 2)  # 1 km cells onto the 50 m grid
        snodas = np.nanmean(sd_fine[:, area], 1)
        days = [t0 + pd.Timedelta(days=int(d)) for d in range(len(snodas))]
        kept = sorted(kept, key=lambda f: fl[f]["date"])
        f_dates = [fl[f]["date"] for f in kept]
        lidar = [float((aso[f][area] * 0.01).mean()) for f in kept]
        released = [float(fl[f]["pred_b"][area].mean()) for f in kept]
        temporal_at = [float(pred_t[steps[f]][area].mean()) for f in kept]
        pred_r, ok_r = released_all_steps(g, bmodels, wy)
        released_steps = pred_r[:, area].mean(1)
        cover = ok_r[:, area].mean(1)  # share of the area with Sentinel-1 and cloud-free Sentinel-2
        good = cover >= 0.8
        released_at = [float(pred_r[steps[f]][area].mean()) for f in kept]

        ax.set_facecolor("#fcfcfb")
        ax.plot(step_dates, temporal, color=C_TEMPORAL, lw=2, marker="o", ms=4, label="temporal model (14-day steps)")
        sdates = np.array(step_dates)
        ax.plot(step_dates, released_steps, color=C_RELEASED, lw=2, label="released model, every step (cube inputs)")
        ax.plot(sdates[good], released_steps[good], ls="none", marker="o", ms=4, color=C_RELEASED)
        ax.plot(sdates[~good], released_steps[~good], ls="none", marker="o", ms=5, mfc="#fcfcfb", mec=C_RELEASED, mew=1.3,
                label="   step with under 80% Sentinel coverage")
        ax.plot(f_dates, released, ls="none", marker="s", ms=8, mfc=C_RELEASED, mec="#fcfcfb", mew=1.5,
                label="released model, flight-date inputs (test tiles)")
        ax.plot(f_dates, lidar, ls="none", marker="D", ms=8, mfc=C_LIDAR, mec="#fcfcfb", mew=1.5,
                label="airborne lidar", zorder=5)
        ax.set_ylim(0, None)
        ax.set_xlim(t0, t0 + pd.Timedelta(days=308))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        ax.set_ylabel("mean snow depth (m)", fontsize=9, color=MUTED)
        site = cube.split("_")[0]
        ax.set_title(f"{site} tile {tile_id}, water year {wy}   ({len(kept)} of {len(names)} flights, "
                     f"{area.mean():.0%} of tile)", fontsize=10.5, color=INK, loc="left")
        # R2 of each model's 22-step series against SNODAS (14-day bin means), SNODAS as the reference
        sn_bins = np.array([np.nanmean(snodas[14 * k:14 * k + 14]) for k in range(td.T)])
        r2 = lambda p: 1 - float(((p - sn_bins) ** 2).sum()) / float(((sn_bins - sn_bins.mean()) ** 2).sum())  # noqa: E731
        r2_t, r2_r = r2(temporal), r2(released_steps)
        print(f"   R2 vs SNODAS bin means: temporal {r2_t:.3f} released {r2_r:.3f} | squared correlation: temporal "
              f"{np.corrcoef(temporal, sn_bins)[0, 1] ** 2:.3f} released {np.corrcoef(released_steps, sn_bins)[0, 1] ** 2:.3f}")
        print(f"{cube}: area {area.mean():.2f} of tile, flights kept {len(kept)}/{len(names)} (with test tile: {len(fl)})")
        for d, li, re, te, rc, f in zip(f_dates, lidar, released, temporal_at, released_at, kept):
            sn = float(snodas[(d - t0).days]) if 0 <= (d - t0).days < len(snodas) else float("nan")
            print(f"   {d.date()}  lidar {li:.2f}  released(test tile) {re:.2f}  released(cube step) {rc:.2f} "
                  f"[coverage {cover[steps[f]]:.2f}]  temporal {te:.2f}  snodas {sn:.2f}")
        print("   step coverage:", " ".join(f"{c:.1f}" for c in cover))
        print("   released by step:", " ".join(f"{v:.2f}" for v in released_steps))
        print("   temporal by step:", " ".join(f"{v:.2f}" for v in temporal))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="upper left", ncol=3, labelcolor=INK, bbox_to_anchor=(0.012, 0.975))
    fig.suptitle(f"Area-mean snow depth through the season on test tiles ({a.run})", fontsize=12, color=INK, x=0.02, y=0.992, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(a.out, dpi=130, facecolor=fig.get_facecolor())
    print("saved", a.out)


if __name__ == "__main__":
    main()
