"""Performance figure in the layout of Fig. 4 of the deep-snow manuscript, for a temporal run (or
the released single model) on the shared test tile-flights.

A) 2D histogram of lidar against predicted depth with marginal histograms; B) histogram of
residuals; C) histogram of relative error. Snow-covered pixels only (lidar depth > 0).
Residuals follow the manuscript: lidar - predicted (pass --sign pred-lidar for the other way).
Relative error is |predicted - lidar| / lidar, in percent, where predicted depth > 0, as in
notebooks/train_val_test/test/test_best_hyperparameters.ipynb.

Reads runs/<run>/residuals.npz (scripts/temporal/compare_released_vs_temporal.py).

  python make_performance_fig4.py --run f3_trainval_widest_last
  python make_performance_fig4.py --run f3_trainval_widest_last --who released
"""
import argparse
import numpy as np, matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

p = argparse.ArgumentParser()
p.add_argument("--run", default="f3_trainval_widest_last")
p.add_argument("--who", default="temporal", choices=["temporal", "released"])
p.add_argument("--sign", default="lidar-pred", choices=["lidar-pred", "pred-lidar"])
p.add_argument("--runs", default="/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/")
p.add_argument("--out", default="/mnt/working/brencher/repos/deep-snow/chats/agu_figures/")
a = p.parse_args()

z = np.load(f"{a.runs}/{a.run}/residuals.npz")
lidar_all = z["lidar"].astype("f8")
snow = lidar_all > 0
lidar = lidar_all[snow]
pred = lidar + z[a.who].astype("f8")[snow]          # stored residual is predicted - lidar
err = lidar - pred if a.sign == "lidar-pred" else pred - lidar
rel = (np.abs(pred - lidar) / lidar * 100)[pred > 0]

nmad = lambda e: 1.4826 * np.median(np.abs(e - np.median(e)))
s = dict(n=len(lidar), rmse=np.sqrt(np.mean(err ** 2)), mae=np.mean(np.abs(err)), r=np.corrcoef(lidar, pred)[0, 1],
         mean=err.mean(), std=err.std(), median=np.median(err), nmad=nmad(err),
         rel_median=np.median(rel), rel_nmad=nmad(rel))
print(a.run, a.who, {k: round(float(v), 3) for k, v in s.items()})

FS, FSS = 16, 13
INK, PURPLE, BLUE = "#1a1a1a", "#7b52ab", "#4c72b0"
fig = plt.figure(figsize=(15.5, 5.6))
outer = fig.add_gridspec(1, 3, width_ratios=[1.55, 0.8, 0.8], wspace=0.56)

# A: 2D histogram with marginals
ga = outer[0].subgridspec(5, 6, hspace=0.12, wspace=0.12, width_ratios=[1, 1, 1, 1, 1, 0.22])
ax = fig.add_subplot(ga[1:, 0:4]); axx = fig.add_subplot(ga[0, 0:4]); axy = fig.add_subplot(ga[1:, 4]); cax = fig.add_subplot(ga[1:, 5])
lo, hi = 0, 12
b2 = np.arange(lo, hi + 0.25, 0.25)
h = ax.hist2d(lidar, pred, bins=[b2, b2], cmap="magma_r", norm=LogNorm(vmin=1, vmax=1e6))
ax.plot([lo, hi], [lo, hi], color=INK, lw=1, alpha=0.4)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_box_aspect(1)
ax.set_xticks(range(0, 13, 2)); ax.set_yticks(range(0, 13, 2))
ax.set_xticklabels(["0", "2", "4", "6", "8", "10", ""])
ax.set_xlabel("Airborne lidar snow depth (m)", fontsize=FS); ax.set_ylabel("Predicted snow depth (m)", fontsize=FS)
ax.text(0.16, 0.97, f"RMSE: {s['rmse']:.2f} m\nMAE: {s['mae']:.2f} m\nR: {s['r']:.2f}", transform=ax.transAxes, va="top", fontsize=FS, color=INK)
b1 = np.arange(lo, hi + 0.2, 0.2)
axx.hist(lidar, bins=b1, color=PURPLE, edgecolor="white", lw=0.5); axx.set_xlim(lo, hi); axx.set_xticks(range(0, 13, 2)); axx.set_xticklabels([])
axx.set_ylabel("Count", fontsize=FSS)
axy.hist(pred, bins=b1, color=PURPLE, edgecolor="white", lw=0.5, orientation="horizontal"); axy.set_ylim(lo, hi); axy.set_yticks(range(0, 13, 2)); axy.set_yticklabels([])
axy.set_xlabel("Count", fontsize=FSS)
mil = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}")
milM = matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e6:g}M")
axy.xaxis.set_major_formatter(milM); axx.yaxis.set_major_formatter(milM)
cb = fig.colorbar(h[3], cax=cax); cb.set_label("Count", fontsize=FSS); cb.ax.tick_params(labelsize=FSS - 1)

# B: residuals
axb = fig.add_subplot(outer[1])
axb.hist(err, bins=np.arange(-2.5, 2.5001, 0.1) - 0.05, color=BLUE, edgecolor="white", lw=0.5)
axb.axvline(0, color=INK, lw=1, alpha=0.4); axb.set_xlim(-2.4, 2.4)
axb.set_xlabel("Error, lidar − predicted (m)" if a.sign == "lidar-pred" else "Error, predicted − lidar (m)", fontsize=FS)
axb.set_ylabel("Pixel count (10$^6$)", fontsize=FS); axb.yaxis.set_major_formatter(mil)
axb.text(0.97, 0.97, f"mean: {s['mean']:.2f} m\nstd: {s['std']:.2f} m".replace("-", "−"), transform=axb.transAxes, ha="right", va="top", fontsize=FS, color=INK)

# C: relative error
axc = fig.add_subplot(outer[2])
axc.hist(rel, bins=np.arange(0, 205, 5), color=BLUE, edgecolor="white", lw=0.5)
axc.set_xlim(-5, 205); axc.set_xlabel("Relative error (%)", fontsize=FS); axc.set_ylabel("Pixel count (10$^6$)", fontsize=FS); axc.yaxis.set_major_formatter(mil)
axc.text(0.97, 0.97, f"median: {s['rel_median']:.1f}%\nNMAD: {s['rel_nmad']:.1f}%", transform=axc.transAxes, ha="right", va="top", fontsize=FS, color=INK)

for letter, x, lx in zip("ABC", (ax, axb, axc), (0.03, 0.03, 0.08)):
    x.text(lx, 0.97, letter, transform=x.transAxes, va="top", fontsize=FS + 8, color=INK)
for x in (ax, axx, axy, axb, axc):
    x.tick_params(labelsize=FSS)
    for sp in ("top", "right"):
        x.spines[sp].set_visible(False)
for x in (axb, axc):
    x.grid(axis="y", alpha=0.25); x.set_axisbelow(True)

name = f"performance_fig4_{a.run}" + ("_released" if a.who == "released" else "")
for ext in ("png", "pdf"):
    fig.savefig(f"{a.out}/{name}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", f"{a.out}/{name}.png")
