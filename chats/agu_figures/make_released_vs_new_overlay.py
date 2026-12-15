"""Released single model against a temporal run on the same test pixels, drawn on shared axes.

A) residuals (lidar - predicted) and B) relative error, snow-covered pixels (lidar > 0), both
models as outlines; C) RMSE of each of the shared test tile-flights (all compared pixels of the
flight), released on x and the temporal run on y. Points below the line: temporal run is better.

Reads runs/<run>/residuals.npz and released_vs_temporal_flights.csv
(scripts/temporal/compare_released_vs_temporal.py).

  python make_released_vs_new_overlay.py --run f3_trainval_widest_last
"""
import argparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--run", default="f3_trainval_widest_last")
p.add_argument("--runs", default="/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/")
p.add_argument("--out", default="/mnt/working/brencher/repos/deep-snow/chats/agu_figures/")
a = p.parse_args()

z = np.load(f"{a.runs}/{a.run}/residuals.npz")
lidar_all = z["lidar"].astype("f8"); snow = lidar_all > 0; lidar = lidar_all[snow]
GREY, BLUE, INK = "#7a7a7a", "#2a6fb8", "#1a1a1a"
models = [("Released model", "released", GREY), ("New model", "temporal", BLUE)]
nmad = lambda e: 1.4826 * np.median(np.abs(e - np.median(e)))
FS, FSS = 17, 14

fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(16.5, 5.4))
eb, rb = np.arange(-2.5, 2.5001, 0.1) - 0.05, np.arange(0, 205, 5)
for i, (name, key, c) in enumerate(models):
    pred = lidar + z[key].astype("f8")[snow]
    err = lidar - pred
    rel = (np.abs(err) / lidar * 100)[pred > 0]
    print(name, "median %.3f NMAD %.3f | rel median %.1f NMAD %.1f" % (np.median(err), nmad(err), np.median(rel), nmad(rel)))
    kw = dict(histtype="step", color=c, lw=2.4 if key == "temporal" else 2.0)
    axa.hist(err, bins=eb, **kw); axb.hist(rel, bins=rb, **kw)
    axa.text(0.97, 0.96 - 0.17 * i, f"{name}\nNMAD: {nmad(err):.2f} m", transform=axa.transAxes, ha="right", va="top", fontsize=FSS + 1, color=c)
    axb.text(0.97, 0.96 - 0.17 * i, f"{name}\nmedian: {np.median(rel):.1f}%", transform=axb.transAxes, ha="right", va="top", fontsize=FSS + 1, color=c)
axa.axvline(0, color=INK, lw=1, alpha=0.35); axa.set_xlim(-1.6, 1.6)
axa.set_xlabel("Error, lidar − predicted (m)", fontsize=FS); axa.set_ylabel("Pixel count (10$^6$)", fontsize=FS)
axb.set_xlim(0, 150); axb.set_xlabel("Relative error (%)", fontsize=FS); axb.set_ylabel("Pixel count (10$^6$)", fontsize=FS)
mil = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}")
axa.yaxis.set_major_formatter(mil); axb.yaxis.set_major_formatter(mil)

f = pd.read_csv(f"{a.runs}/{a.run}/released_vs_temporal_flights.csv")
if "min16k" in f:
    f = f[f["min16k"] == 1]  # per-flight scores only where the tile-flight has at least 16384 valid pixels
x, y = f["released_rmse"].values, f["temporal_rmse"].values
better = y < x
print("flights", len(f), "new better on", int(better.sum()))
hi = 1.05 * max(x.max(), y.max())
axc.plot([0, hi], [0, hi], color=INK, lw=1, alpha=0.45)
axc.scatter(x[better], y[better], s=70, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
axc.scatter(x[~better], y[~better], s=70, color=GREY, edgecolor="white", lw=1.2, zorder=3)
axc.set_xlim(0, hi); axc.set_ylim(0, hi); axc.set_box_aspect(1)
axc.set_xlabel("Released model RMSE (m)", fontsize=FS); axc.set_ylabel("New model RMSE (m)", fontsize=FS)
axc.text(0.96, 0.05, f"New model better\n{int(better.sum())} of {len(f)} flights", transform=axc.transAxes, ha="right", va="bottom", fontsize=FSS + 1, color=BLUE)
axc.text(0.04, 0.95, f"Released better\n{int((~better).sum())} of {len(f)}", transform=axc.transAxes, ha="left", va="top", fontsize=FSS + 1, color=GREY)

for ax in (axa, axb, axc):
    ax.tick_params(labelsize=FSS); ax.grid(alpha=0.22); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.tight_layout(w_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(f"{a.out}/released_vs_new_overlay_{a.run}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", f"{a.out}/released_vs_new_overlay_{a.run}.png")
