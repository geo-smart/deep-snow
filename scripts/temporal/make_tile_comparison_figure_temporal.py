#!/usr/bin/env python
"""
Test-tile comparison figure: released deep-snow model vs. a temporal model run, in the layout of
scripts/experiments/make_tile_comparison_figure_gan.py (maps, residual maps, prediction
difference, residual and difference histograms), on whole 32 km test tiles.

Baseline: the recommended single released ResDepth model (deep_snow.resources.
get_default_single_model_path, the default of the GitHub prediction workflows), no bias correction, run on data/test_tiles as in
notebooks/train_val_test/test/test_best_hyperparameters.ipynb (641 px tiles cropped to 640).
Temporal: best checkpoint of the given run, prediction at the flight's 14-day step.
Pixels are compared where lidar is valid in both sources and the baseline's Sentinel-1 and
Sentinel-2 gap maps are zero (the baseline's own evaluation mask).

Usage:
    python make_tile_comparison_figure_temporal.py --run run01 --out OUT.png \
        FLIGHT:CUBE [FLIGHT:CUBE ...]
    e.g. ASO_50M_SD_Kings_20230528_clean:Kings_utm11n_tile119_wy2023
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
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
SITE_DISPLAY_NAMES = {"USCATE": "Tuolumne", "USCAKN": "Kings", "USCAKC": "Kings", "USCATB": "Tuolumne"}
BASELINE_COLOR = "#4C72B0"
TEMPORAL_COLOR = "#C44E52"
COL_TITLES = [
    "airborne lidar reference", "released model prediction", "temporal model prediction",
    "released model residual\n(lidar reference - released)",
    "temporal residual\n(lidar reference - temporal)",
    "prediction difference\n(temporal - released)",
    "residual distributions\n(snow pixels)", "prediction difference\ndistribution (snow pixels)",
]


def baseline_predict(flight, tile_id, device="cuda"):
    """Ensemble-median depth (m) on the 640 px test tile, plus lidar (m), validity mask and y/x coords."""
    path = TEST_TILES_DIR / f"{flight}_tile{tile_id}.nc"
    raw = xr.open_dataset(path)
    cropped = raw.isel(x=slice(0, 640), y=slice(0, 640)).load()
    raw.close()
    valid = (cropped["aso_gap_map"] + cropped["rtc_gap_map"] + cropped["s2_gap_map"]).values == 0
    xs, ys = cropped.x.values, cropped.y.values
    tmp_dir = Path(tempfile.mkdtemp(prefix="temporal_fig_"))
    tmp_path = tmp_dir / path.name
    cropped.to_netcdf(tmp_path)
    cropped.close()
    ds = deep_snow.dataset.Datasetv2([str(tmp_path)], SELECTED_CHANNELS_BASE, norm=True, augment=False, cache_data=False)
    data = {name: t[None] for name, t in zip(SELECTED_CHANNELS_BASE, ds[0])}
    inputs = torch.cat([data[c] for c in INPUT_CHANNELS_BASE], dim=1).to(device)
    norm = deep_snow.dataset.norm_dict["aso_sd"]
    preds = []
    for mp in [get_default_single_model_path()]:
        model = deep_snow.models.ResDepth(n_input_channels=len(INPUT_CHANNELS_BASE), depth=5).to(device)
        model.load_state_dict(torch.load(mp, weights_only=True))
        model.eval()
        with torch.no_grad():
            preds.append(deep_snow.dataset.undo_norm(model(inputs), norm).cpu().squeeze().numpy())
        del model
    aso = deep_snow.dataset.undo_norm(data["aso_sd"], norm).squeeze().numpy()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return np.clip(np.median(preds, 0), 0, None), aso, valid, ys, xs


def temporal_predict(model, cube_path, flight):
    """Depth (m) at the flight's step over the whole tile, plus lidar (m, NaN = nodata) and y/x coords."""
    import zarr
    g = zarr.open_consolidated(str(cube_path), mode="r")
    names = [str(n) for n in g["flight_name"][:]]
    f = names.index(flight)
    step = int(g["flight_step"][f])
    ds = td.TemporalCubes.__new__(td.TemporalCubes)
    ds.paths, ds._groups, ds._coarse = [cube_path], {}, {}
    x, _, _ = ds.load_crop(0, 0, 0)
    pred = np.zeros((td.TILE, td.TILE), "float32")
    for wy, qy in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
        for wx, qx in ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640))):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(x[None, :, :, wy, wx].cuda())[0, step].float().clamp(0, 1).cpu().numpy()
            pred[qy, qx] = p[qy.start - wy.start:qy.stop - wy.start, qx.start - wx.start:qx.stop - wx.start]
    aso = g["aso_sd"][f]
    aso = np.where(aso == td.I16_NODATA, np.nan, aso * 0.01)
    return pred * td.SD_MAX, aso, g["y"][:], g["x"][:], step


SNOW_MIN = 0.01  # m; lidar depth at or above this counts as snow


def nmad(e):
    return 1.4826 * float(np.median(np.abs(e - np.median(e))))


def build_figure(run, pairs, output_path):
    ck = torch.load(td.ROOT / "runs" / run / "best.pt", map_location="cuda", weights_only=False)
    td.NORM = ck["args"].get("norm", "v1")  # input normalization scheme the model was trained with
    model = build_model(len(ck["channels"]), ck["args"], keep=ck.get("keep")).cuda().eval()
    model.load_state_dict(ck["model"])
    td.CROP = td.TILE

    blues = mpl.colormaps["Blues"].copy(); blues.set_bad("lightgray")
    rdbu = mpl.colormaps["RdBu"].copy(); rdbu.set_bad("lightgray")
    puor = mpl.colormaps["PuOr"].copy(); puor.set_bad("lightgray")
    n_cols = len(COL_TITLES)
    fig, axes = plt.subplots(len(pairs), n_cols, figsize=(2.6 * n_cols, 2.6 * len(pairs)),
                             constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.015, hspace=0.01)

    for row, (flight, cube) in enumerate(pairs):
        tile_id = cube.split("_tile")[1].split("_")[0]
        cube_path = next(td.ROOT.glob(f"*/{cube}.zarr"))
        pred_t, aso_t, yt, xt, step = temporal_predict(model, cube_path, flight)
        pred_b, aso_b, valid_b, yb, xb = baseline_predict(flight, tile_id)
        # both sources are on the same 50 m tile grid; check before comparing pixel by pixel
        shift = (float(np.abs(xt - xb).max()), float(np.abs(yt - yb).max()))
        # some test tiles sit a few metres off the cube grid; each model is scored against the lidar
        # on its own grid, so only the difference map is affected by the sub-pixel offset
        assert max(shift) < 25.0, f"grids differ by more than half a pixel for {flight}: {shift}"
        valid = valid_b & np.isfinite(aso_t)
        lidar_gap = float(np.abs(aso_t[valid] - aso_b[valid]).mean())

        aso_m = np.where(valid, aso_t, np.nan)
        pb, pt = np.where(valid, pred_b, np.nan), np.where(valid, pred_t, np.nan)
        err_b, err_t, diff = np.where(valid, aso_b, np.nan) - pb, aso_m - pt, pt - pb
        eb, et, dv = err_b[valid], err_t[valid], diff[valid]
        # histograms and their statistics use only pixels where the lidar shows snow: snow-free pixels
        # predicted as snow-free give a spike of exact zeros that hides the shape of the distribution
        snow = valid & (aso_t >= SNOW_MIN) & (aso_b >= SNOW_MIN)
        ebs, ets, dvs = err_b[snow], err_t[snow], diff[snow]

        depth_vmax = float(np.nanpercentile(np.stack([aso_m, pb, pt]), 99.8))
        err_max = float(np.percentile(np.abs(np.concatenate([eb, et])), 99.5))
        diff_max = float(np.percentile(np.abs(dv), 99.5))
        panels = [aso_m, pb, pt, err_b, err_t, diff]
        cmaps = [blues, blues, blues, rdbu, rdbu, puor]
        vranges = [(0, depth_vmax)] * 3 + [(-err_max, err_max)] * 2 + [(-diff_max, diff_max)]
        for col, (panel, cmap, (vmin, vmax_)) in enumerate(zip(panels, cmaps, vranges)):
            ax = axes[row, col]
            im = ax.imshow(panel, cmap=cmap, vmin=vmin, vmax=vmax_, interpolation="nearest")
            fig.colorbar(im, ax=ax, shrink=0.75, pad=0.03, label="m")
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(COL_TITLES[col], fontsize=9)

        site, date = flight.split("_")[3], flight.split("_")[4]
        axes[row, 0].set_ylabel(f"{SITE_DISPLAY_NAMES.get(site, site)}_{date}", fontsize=10)
        mae_b, mae_t = np.abs(eb).mean(), np.abs(et).mean()
        axes[row, 3].set_title((COL_TITLES[3] + f"\nMAE={mae_b:.3f} m") if row == 0 else f"MAE={mae_b:.3f} m", fontsize=9)
        axes[row, 4].set_title((COL_TITLES[4] + f"\nMAE={mae_t:.3f} m") if row == 0 else f"MAE={mae_t:.3f} m", fontsize=9)

        res_lim = np.percentile(np.abs(np.concatenate([ebs, ets])), 99) * 1.1
        bins = np.linspace(-res_lim, res_lim, 50)
        ax_h = axes[row, 6]
        ax_h.hist(ebs, bins=bins, density=True, alpha=0.5, color=BASELINE_COLOR, label="released")
        ax_h.hist(ets, bins=bins, density=True, alpha=0.5, color=TEMPORAL_COLOR, label="temporal")
        ax_h.axvline(0, color="k", linewidth=0.8, linestyle="--")
        ax_h.set_xlim(-res_lim, res_lim)
        ax_h.set_xlabel("lidar reference - predicted (m)", fontsize=8)
        ax_h.set_ylabel("density", fontsize=8)
        ax_h.tick_params(labelsize=7)
        if row == 0:
            ax_h.legend(fontsize=7, frameon=False, loc="upper left")
        stats_text = (f"released: median={np.median(ebs):+.3f}, NMAD={nmad(ebs):.3f}\n"
                      f"temporal: median={np.median(ets):+.3f}, NMAD={nmad(ets):.3f}")
        ax_h.set_title((COL_TITLES[6] + "\n" + stats_text) if row == 0 else stats_text, fontsize=7.5)

        diff_lim = np.percentile(np.abs(dvs), 99) * 1.1
        ax_d = axes[row, 7]
        ax_d.hist(dvs, bins=np.linspace(-diff_lim, diff_lim, 50), density=True, alpha=0.7, color="#8172B2")
        ax_d.axvline(0, color="k", linewidth=0.8, linestyle="--")
        ax_d.set_xlim(-diff_lim, diff_lim)
        ax_d.set_xlabel("temporal - released (m)", fontsize=8)
        ax_d.set_ylabel("density", fontsize=8)
        ax_d.tick_params(labelsize=7)
        diff_stats = f"median={np.median(dvs):+.3f}, NMAD={nmad(dvs):.3f}"
        ax_d.set_title((COL_TITLES[7] + "\n" + diff_stats) if row == 0 else diff_stats, fontsize=7.5)

        rmse = lambda e: float(np.sqrt((e ** 2).mean()))  # noqa: E731
        r2 = lambda e: 1 - float((e ** 2).mean()) / float(aso_t[valid].var())  # noqa: E731
        print(f"{flight} tile{tile_id} step {step}: {valid.mean():.2f} of tile compared, grid offset {max(shift):.1f} m, lidar sources differ by {lidar_gap:.3f} m | "
              f"released MAE {mae_b:.3f} RMSE {rmse(eb):.3f} bias {-eb.mean():+.3f} R2 {r2(eb):.3f} | "
              f"temporal MAE {mae_t:.3f} RMSE {rmse(et):.3f} bias {-et.mean():+.3f} R2 {r2(et):.3f}", flush=True)

    fig.suptitle(f"Held-out test tiles: released deep-snow model vs. temporal model ({run})", fontsize=13)
    fig.savefig(output_path, dpi=120, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"saved {output_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("pairs", nargs="+")
    a = ap.parse_args()
    build_figure(a.run, [tuple(p.split(":")) for p in a.pairs], a.out)
