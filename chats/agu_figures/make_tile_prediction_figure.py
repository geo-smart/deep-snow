"""One test tile-flight, four panels: lidar snow depth, predicted snow depth, difference map and
histogram of differences (lidar - predicted, the manuscript's sign), for a temporal run.

The prediction is the run's best.pt applied to the whole 32 km test cube (640 x 640 px at 50 m), at
the flight's 14-day step. Inference in overlapping 384 px windows, blended (the scoring script uses
2 x 2 windows with a hard cut, which leaves a faint seam; --windowed reproduces that).
Pixels shown and counted: lidar valid in the cube. Histogram and statistics: lidar depth > 0.

  python make_tile_prediction_figure.py --run f3_trainval_widest_last \
      --cube Kings_utm11n_tile119_wy2023 --flight ASO_50M_SD_Kings_20230331_clean
"""
import argparse, sys
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/mnt/working/brencher/repos/deep-snow/scripts/temporal")
import temporal_dataset as td
from temporal_model import build_model

p = argparse.ArgumentParser()
p.add_argument("--run", default="f3_trainval_widest_last")
p.add_argument("--cube", default="Kings_utm11n_tile119_wy2023")
p.add_argument("--flight", default="ASO_50M_SD_Kings_20230331_clean")
p.add_argument("--vmax", type=float, default=None, help="upper limit of the depth colour scale (m)")
p.add_argument("--windowed", action="store_true", help="2 x 2 windows with a hard cut, as the scoring script, instead of blended overlapping windows")
p.add_argument("--who", default="temporal", choices=["temporal", "released"],
               help="released: the recommended single released model on data/test_tiles, aligned to the cube grid by a whole-pixel\n"
                    "shift and shown against the test tile's own lidar, as in compare_released_vs_temporal.py")
p.add_argument("--crop", default=None, help="y0,y1,x0,x1 in cube pixels: show and score only this window (the whole tile is still predicted)")
p.add_argument("--left-label", default=None, help="vertical label at the left; \\n for a line break (default: site and date)")
p.add_argument("--hist-ymax", type=float, default=None, help="upper limit of the histogram count axis (to match two figures)")
p.add_argument("--tag", default="", help="suffix for the output file name")
p.add_argument("--dmax", type=float, default=1.5, help="limit of the difference colour scale (m)")
p.add_argument("--out", default="/mnt/working/brencher/repos/deep-snow/chats/agu_figures/")
a = p.parse_args()

run = td.ROOT / "runs" / a.run
ck = torch.load(run / "best.pt", map_location="cuda", weights_only=False)
td.NORM = ck["args"].get("norm", "v1")
model = build_model(len(ck["channels"]), ck["args"], keep=ck.get("keep")).cuda().eval()
model.load_state_dict(ck["model"])
td.CROP = td.TILE
ds = td.TemporalCubes("test", "grid")
ci = [q.name[:-5] for q in ds.paths].index(a.cube)
g = ds._group(ci)
f = [str(n) for n in g["flight_name"][:]].index(a.flight)
step = int(g["flight_step"][f])
if a.who == "temporal":
    x, _, _ = ds.load_crop(ci, 0, 0)
    pred = np.zeros((td.T, td.TILE, td.TILE), "float32")
    if a.windowed:  # 2 x 2 windows with a hard cut, as the scoring script
        W = ((slice(0, 384), slice(0, 320)), (slice(256, 640), slice(320, 640)))
        for wy, qy in W:
            for wx, qx in W:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    q = model(x[None, :, :, wy, wx].cuda())[0].float().clamp(0, 1).cpu().numpy()
                pred[:, qy, qx] = q[:, qy.start - wy.start:qy.stop - wy.start, qx.start - wx.start:qx.stop - wx.start]
    else:  # 384 px windows every 64 px, averaged with a weight that tapers to the window edge (no seams)
        t = np.minimum(np.arange(384) + 1, 384 - np.arange(384)).astype("float32")
        w2 = np.minimum.outer(t, t); wsum = np.zeros((td.TILE, td.TILE), "float32")
        for y0 in range(0, 257, 64):
            for x0 in range(0, 257, 64):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    q = model(x[None, :, :, y0:y0 + 384, x0:x0 + 384].cuda())[0].float().clamp(0, 1).cpu().numpy()
                pred[:, y0:y0 + 384, x0:x0 + 384] += q * w2; wsum[y0:y0 + 384, x0:x0 + 384] += w2
        pred /= wsum
    pred = pred[step] * td.SD_MAX
    raw = g["aso_sd"][f]
    lidar = np.where(raw == td.I16_NODATA, np.nan, raw * 0.01).astype("f4")
    pred = np.where(np.isfinite(lidar), pred, np.nan)
else:
    import tempfile, xarray as xr
    from pathlib import Path
    REPO = Path("/mnt/working/brencher/repos/deep-snow")
    sys.path[:0] = [str(REPO), str(REPO / "scripts" / "experiments")]
    import deep_snow.dataset, deep_snow.models
    from deep_snow.resources import get_default_single_model_path
    from train_common import INPUT_CHANNELS_BASE, SELECTED_CHANNELS_BASE
    tile_id = a.cube.split("_tile")[1].split("_")[0]
    rawt = xr.open_dataset(REPO / "data" / "test_tiles" / f"{a.flight}_tile{tile_id}.nc")
    yt, xt = g["y"][:], g["x"][:]
    kx = int(round((xt[0] - float(rawt.x.values[0])) / float(rawt.x.values[1] - rawt.x.values[0])))
    ky = int(round((yt[0] - float(rawt.y.values[0])) / float(rawt.y.values[1] - rawt.y.values[0])))
    sx, sy = max(kx, 0), max(ky, 0)
    cropped = rawt.isel(x=slice(sx, sx + 640), y=slice(sy, sy + 640)).load(); rawt.close()
    cx, cy = sx - kx, sy - ky
    print("grid shift (px)", kx, ky, "residual offset (m)", float(cropped.x.values[0] - xt[cx]), float(cropped.y.values[0] - yt[cy]))
    gap = (cropped["aso_gap_map"] + cropped["rtc_gap_map"] + cropped["s2_gap_map"]).values == 0
    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / f"{a.flight}_tile{tile_id}.nc"; cropped.to_netcdf(fp)  # the dataset reads the date from the file name
        bds = deep_snow.dataset.Datasetv2([str(fp)], SELECTED_CHANNELS_BASE, norm=True, augment=False, cache_data=False)
        data = {k: t[None] for k, t in zip(SELECTED_CHANNELS_BASE, bds[0])}
    rm = deep_snow.models.ResDepth(n_input_channels=len(INPUT_CHANNELS_BASE), depth=5).cuda()
    rm.load_state_dict(torch.load(get_default_single_model_path(), weights_only=True)); rm.eval()
    norm = deep_snow.dataset.norm_dict["aso_sd"]
    with torch.no_grad():
        pr = deep_snow.dataset.undo_norm(rm(torch.cat([data[c] for c in INPUT_CHANNELS_BASE], dim=1).cuda()), norm).cpu().squeeze().numpy()
    al = deep_snow.dataset.undo_norm(data["aso_sd"], norm).squeeze().numpy()
    # onto the cube's pixel indices, so --crop means the same window for both models
    lidar = np.full((640, 640), np.nan, "f4"); pred = np.full((640, 640), np.nan, "f4")
    ny, nx = 640 - cy, 640 - cx
    lidar[cy:, cx:] = np.where(gap, al, np.nan)[:ny, :nx]; pred[cy:, cx:] = np.where(gap, np.clip(pr, 0, None), np.nan)[:ny, :nx]
if a.crop:
    y0, y1, x0, x1 = (int(v) for v in a.crop.split(","))
    lidar, pred = lidar[y0:y1, x0:x1], pred[y0:y1, x0:x1]
diff = lidar - pred

snow = np.isfinite(lidar) & (lidar > 0)
e = diff[snow].astype("f8")
nmad = 1.4826 * np.median(np.abs(e - np.median(e)))
r2 = 1 - (e ** 2).mean() / lidar[snow].astype("f8").var()
print(a.cube, a.flight, "step", step, "valid px", int(np.isfinite(lidar).sum()), "snow px", int(snow.sum()))
print("snow pixels: median %.3f  NMAD %.3f  mean %.3f  std %.3f  RMSE %.3f  coef.det %.3f  lidar mean %.2f" % (
    np.median(e), nmad, e.mean(), e.std(), np.sqrt((e ** 2).mean()), r2, lidar[snow].mean()))

# Layout and labelling after manuscript Fig. 3: panel labels on top, colour bars at the side, a
# vertical label at the left (--left-label; default: site and date from the names).
FS, FSS = 17, 14
vmax = a.vmax or float(np.ceil(np.nanpercentile(lidar, 99.5)))
H, Wd = lidar.shape
fig = plt.figure(figsize=(20, 5.0 * H / Wd + 0.5))
gs = fig.add_gridspec(1, 8, width_ratios=[1, 1, 0.045, 0.24, 1, 0.045, 0.52, 0.8], wspace=0.06)
axes = [fig.add_subplot(gs[i]) for i in (0, 1, 4, 7)]
cax_d, cax_e = fig.add_subplot(gs[2]), fig.add_subplot(gs[5])
depth_cmap = plt.get_cmap("Blues").copy(); depth_cmap.set_bad("#d9d9d9")
diff_cmap = plt.get_cmap("RdBu").copy(); diff_cmap.set_bad("#d9d9d9")
panels = [(lidar, depth_cmap, 0, vmax, "Airborne lidar snow depth"), (pred, depth_cmap, 0, vmax, "Predicted snow depth"),
          (diff, diff_cmap, -a.dmax, a.dmax, "Error (lidar − predicted)")]
hs = []
for ax, (im, cm, lo, hi, lab) in zip(axes, panels):
    hs.append(ax.imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest", aspect="equal"))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(lab, fontsize=FS, loc="left", pad=6)
    for sp in ax.spines.values():
        sp.set_color("#888888")
for cax, h, lab, ext in ((cax_d, hs[1], "Snow depth (m)", "max"), (cax_e, hs[2], "Error (m)", "both")):
    cb = fig.colorbar(h, cax=cax, extend=ext); cb.set_label(lab, fontsize=FS, rotation=270, labelpad=22); cb.ax.tick_params(labelsize=FSS)
if a.left_label is None:
    import datetime
    d = datetime.datetime.strptime(a.flight.split("_")[4], "%Y%m%d")
    left = f"{a.flight.split('_')[3]}\n{d.strftime('%B')} {d.day}, {d.year}"
else:
    left = a.left_label.replace("\\n", "\n")
axes[0].set_ylabel(left, fontsize=FS - 1, labelpad=8, linespacing=1.25)
# scale bar (50 m pixels)
ax = axes[0]
bar_px, bar_lab = (200, "10 km") if Wd > 400 else (20, "1 km") if Wd > 120 else (10, "500 m")
bx0, by = 0.05 * Wd, 0.955 * H
ax.plot([bx0, bx0 + bar_px], [by, by], color="#1a1a1a", lw=4, solid_capstyle="butt")
ax.text(bx0 + bar_px / 2, by - 0.022 * H, bar_lab, ha="center", va="bottom", fontsize=FSS, color="#1a1a1a",
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1.5))

ax = axes[3]
bw = 0.1 if a.dmax > 1 else 0.05
ax.hist(e, bins=np.arange(-2.5, 2.5001, bw) - bw / 2, color="#4c72b0", edgecolor="white", lw=0.5)
ax.axvline(0, color="#1a1a1a", lw=1, alpha=0.4); ax.set_xlim(-1.07 * a.dmax, 1.07 * a.dmax); ax.set_ylim(0, a.hist_ymax or ax.get_ylim()[1] * 1.22)
ax.set_title("Error histogram", fontsize=FS, loc="left", pad=6)
ax.set_xlabel("Error (m)", fontsize=FS); ax.set_ylabel("Pixel count", fontsize=FS)
if e.size > 50000:
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e3:g}k"))
ax.text(0.97, 0.97, f"median: {np.median(e):.2f} m\nNMAD: {nmad:.2f} m".replace("-", "−"), transform=ax.transAxes, ha="right", va="top", fontsize=FS - 1)
ax.tick_params(labelsize=FSS); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
# colour bars and histogram take the height of the maps
fig.canvas.draw()
m = axes[0].get_position()
for x in (cax_d, cax_e, ax):
    q = x.get_position(); x.set_position([q.x0, m.y0, q.width, m.height])

name = f"tile_prediction_{a.run}_{a.flight.replace('ASO_50M_SD_', '').replace('_clean', '')}_{a.cube.split('_')[2]}" + ("_windowed" if a.windowed else "") + a.tag + ("_released" if a.who == "released" else "")
for ext in ("png", "pdf"):
    fig.savefig(f"{a.out}/{name}.{ext}", dpi=250, bbox_inches="tight")
print("wrote", f"{a.out}/{name}.png")
