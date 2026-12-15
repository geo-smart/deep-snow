"""2D histograms of lidar against predicted snow depth for the released single model, the final
model with SNODAS (f3) and the final model without it (n1), three across, with RMSE, MAE and R2.

Snow-covered pixels only (lidar depth > 0) of the 157 shared test tile-flights, identical pixels in
the three panels; style of panel A of make_performance_fig4.py. R2 is the coefficient of
determination (1 - SSE / SST), not the squared correlation.

Reads runs/<run>/residuals.npz (scripts/temporal/compare_released_vs_temporal.py).

  python make_snodas_vs_nosnodas_hist2d.py
"""
import argparse
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

p = argparse.ArgumentParser()
p.add_argument("--with-run", default="f3_trainval_widest_last")
p.add_argument("--without-run", default="n1_trainval_widest_nosnodas_last")
a = p.parse_args()
R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
zw, zo = np.load(R + a.with_run + "/residuals.npz"), np.load(R + a.without_run + "/residuals.npz")
assert np.array_equal(zw["lidar"], zo["lidar"])
lidar_all = zw["lidar"].astype("f8"); snow = lidar_all > 0; lidar = lidar_all[snow]
models = [("Released model", zw["released"]), ("With SNODAS", zw["temporal"]), ("Without SNODAS", zo["temporal"])]

FS, FSS, INK = 18, 15, "#1a1a1a"
lo, hi = 0, 12
b2 = np.arange(lo, hi + 0.25, 0.25)
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.9), sharey=True)
for ax, (name, res) in zip(axes, models):
    e = res.astype("f8")[snow]; pred = lidar + e
    rmse, mae = np.sqrt(np.mean(e ** 2)), np.mean(np.abs(e))
    r2 = 1 - np.sum(e ** 2) / np.sum((lidar - lidar.mean()) ** 2)
    print(f"{name:15s} n {len(e)}  RMSE {rmse:.3f}  MAE {mae:.3f}  R2 {r2:.3f}")
    h = ax.hist2d(lidar, pred, bins=[b2, b2], cmap="magma_r", norm=LogNorm(vmin=1, vmax=1e6))
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1, alpha=0.4)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_box_aspect(1)
    ax.set_xticks(range(0, 13, 2)); ax.set_yticks(range(0, 13, 2)); ax.tick_params(labelsize=FSS)
    ax.set_xlabel("Airborne lidar snow depth (m)", fontsize=FS)
    ax.text(0.04, 0.965, f"{name}\n", transform=ax.transAxes, va="top", fontsize=FS, color=INK, fontweight="bold", zorder=6)
    ax.text(0.04, 0.965, f"\nRMSE: {rmse:.2f} m\nMAE: {mae:.2f} m\nR²: {r2:.2f}", transform=ax.transAxes, va="top", fontsize=FS - 1, color=INK, linespacing=1.35,
            zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, boxstyle="round,pad=0.35"))
axes[0].set_ylabel("Predicted snow depth (m)", fontsize=FS)
fig.tight_layout(w_pad=1.2)
cb = fig.colorbar(h[3], ax=axes, fraction=0.016, pad=0.015); cb.set_label("Pixel count", fontsize=FSS); cb.ax.tick_params(labelsize=FSS - 1)
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"snodas_vs_nosnodas_hist2d.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "snodas_vs_nosnodas_hist2d.png")
