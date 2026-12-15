"""Airborne lidar snow depth and predicted snow depth side by side for one test tile-flight (default: the tile and
14-day step shown in make_inputs_new_models.py), in that figure's style, one shared colour scale.

The prediction is the run's best.pt applied to the whole 32 km test cube (640 x 640 px at 50 m) at the flight's
step, in --win px windows (default 192) every 64 px blended with a tapering weight (as make_tile_prediction_figure.py). Inference
runs on the CPU by default so it does not compete with a training job for GPU memory; the prediction is cached in
/tmp. Pixels without valid lidar are grey in the lidar panel; the prediction covers the whole tile.

  python make_lidar_vs_predicted.py [--run f3_trainval_widest_last] [--cube ...] [--flight ...] [--device cuda]
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/mnt/working/brencher/repos/deep-snow/scripts/temporal")
import temporal_dataset as td
from temporal_model import build_model

p = argparse.ArgumentParser()
p.add_argument("--run", default="f3_trainval_widest_last")
p.add_argument("--cube", default="Tuolumne_utm11n_tile53_wy2019")
p.add_argument("--flight", default="ASO_50M_SD_USCATE_20190417_clean")
p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
p.add_argument("--win", type=int, default=192, help="inference window (px); 384 as make_tile_prediction_figure.py needs more than 4 GB of GPU memory")
p.add_argument("--vmax", type=float, default=None, help="upper limit of the depth colour scale (m)")
a = p.parse_args()
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"

ck = torch.load(td.ROOT / "runs" / a.run / "best.pt", map_location="cpu", weights_only=False)
td.NORM = ck["args"].get("norm", "v1")
td.CROP = td.TILE
ds = td.TemporalCubes("test", "grid")
ci = [q.name[:-5] for q in ds.paths].index(a.cube)
g = ds._group(ci)
f = [str(n) for n in g["flight_name"][:]].index(a.flight)
step = int(g["flight_step"][f])
cache = Path(f"/tmp/pred_{a.run}_{a.cube}_step{step}.npy")
if cache.exists():
    pred = np.load(cache)
else:
    if a.device == "cuda":   # cap this process at ~4.3 GB so it cannot take memory from a training job on the same GPU
        torch.cuda.set_per_process_memory_fraction(0.18)
    model = build_model(len(ck["channels"]), ck["args"], keep=ck.get("keep")).to(a.device).eval()
    model.load_state_dict(ck["model"])
    x, _, _ = ds.load_crop(ci, 0, 0)
    t = np.minimum(np.arange(a.win) + 1, a.win - np.arange(a.win)).astype("float32")
    w2 = np.minimum.outer(t, t); wsum = np.zeros((td.TILE, td.TILE), "float32"); pred = np.zeros((td.TILE, td.TILE), "float32")
    for y0 in range(0, td.TILE - a.win + 1, 64):
        for x0 in range(0, td.TILE - a.win + 1, 64):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
                q = model(x[None, :, :, y0:y0 + a.win, x0:x0 + a.win].to(a.device))[0, step].float().clamp(0, 1).cpu().numpy()
            pred[y0:y0 + a.win, x0:x0 + a.win] += q * w2; wsum[y0:y0 + a.win, x0:x0 + a.win] += w2
    pred = pred / wsum * td.SD_MAX
    np.save(cache, pred)
raw = g["aso_sd"][f]
lidar = np.where(raw == td.I16_NODATA, np.nan, raw * 0.01).astype("f4")
snow = np.isfinite(lidar) & (lidar > 0)   # the prediction is shown for the whole tile, not clipped to the lidar extent
e = (pred - lidar)[snow].astype("f8")
print(a.cube, a.flight, "step", step, "valid fraction %.2f" % np.isfinite(lidar).mean(),
      "snow px: median %.3f NMAD %.3f RMSE %.3f" % (np.median(e), 1.4826 * np.median(np.abs(e - np.median(e))), np.sqrt((e ** 2).mean())))

# Same style as make_inputs_new_models.py: two bare maps with a small label above each, same panel size and gap,
# no colour bar, frame or scale bar. Shared colour scale 0 to --vmax (default: 99.5th percentile of lidar, rounded up).
vmax = a.vmax or float(np.ceil(np.nanpercentile(lidar, 99.5)))
CELL, GAP, LAB, LEFT = 2.05, 0.28, 0.30, 0.15
W, H = LEFT * 2 + 2 * CELL + GAP, LAB + CELL + 0.12
fig = plt.figure(figsize=(W, H))
cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("0.82")
for i, (im, lab) in enumerate(((lidar, "lidar snow depth"), (pred, "predicted snow depth"))):
    ax = fig.add_axes([(LEFT + i * (CELL + GAP)) / W, 0.06 / H, CELL / W, CELL / H])
    ax.imshow(np.ma.masked_invalid(im), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(lab, fontsize=14.5, pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
print("colour scale 0 to", vmax, "m")
name = f"lidar_vs_predicted_{a.run}_{a.flight.replace('ASO_50M_SD_', '').replace('_clean', '')}_{a.cube.split('_')[2]}"
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"{name}.{ext}", dpi=200 if ext == "png" else 150)
print("wrote", OUT + name + ".png")
