"""Test performance of the final model with SNODAS (f3) and without it (n1), with the released
single model for reference, on shared axes. Layout of make_released_vs_new_overlay.py.

A) residuals (lidar - predicted) and B) relative error (|predicted - lidar| / lidar where predicted
depth > 0), snow-covered pixels (lidar > 0), as outlines; C) RMSE of each test tile-flight with at
least 16,384 valid pixels (all compared pixels of the flight): released model on x, each new model
on y. Points below the line: better than the released model.

Reads runs/<run>/residuals.npz and released_vs_temporal_flights.csv for both runs
(scripts/temporal/compare_released_vs_temporal.py; 157 tile-flights, identical pixels).

  python make_snodas_vs_nosnodas_performance.py
"""
import argparse
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--with-run", default="f3_trainval_widest_last")
p.add_argument("--without-run", default="n1_trainval_widest_nosnodas_last")
a = p.parse_args()
R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
GREY, BLUE, ORANGE, INK = "#7a7a7a", "#1f5fa5", "#E07B39", "#1a1a1a"   # as in make_permutation_categories_snodas.py
zw, zo = np.load(R + a.with_run + "/residuals.npz"), np.load(R + a.without_run + "/residuals.npz")
assert np.array_equal(zw["lidar"], zo["lidar"])
lidar_all = zw["lidar"].astype("f8"); snow = lidar_all > 0; lidar = lidar_all[snow]
models = [("Released", zw["released"], GREY, 2.0), ("With SNODAS", zw["temporal"], BLUE, 2.4), ("Without SNODAS", zo["temporal"], ORANGE, 2.4)]
nmad = lambda e: 1.4826 * np.median(np.abs(e - np.median(e)))
FS, FSS = 17, 14

fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(16.5, 5.4))
eb, rb = np.arange(-2.5, 2.5001, 0.1) - 0.05, np.arange(0, 205, 5)
for i, (name, res, c, lw) in enumerate(models):
    r = res.astype("f8")
    pred = lidar + r[snow]; err = lidar - pred
    rel = (np.abs(err) / lidar * 100)[pred > 0]
    print(f"{name:15s} snow px: median {np.median(err):+.3f} NMAD {nmad(err):.3f} | rel median {np.median(rel):.1f}% | all px RMSE {np.sqrt(np.mean(r ** 2)):.3f}")
    axa.hist(err, bins=eb, histtype="step", color=c, lw=lw); axb.hist(rel, bins=rb, histtype="step", color=c, lw=lw)
    axa.text(0.98, 0.97 - 0.17 * i, f"{name}\nNMAD: {nmad(err):.2f} m", transform=axa.transAxes, ha="right", va="top", fontsize=FSS, color=c)
    axb.text(0.98, 0.97 - 0.17 * i, f"{name}\nmedian: {np.median(rel):.1f}%", transform=axb.transAxes, ha="right", va="top", fontsize=FSS, color=c)
axa.axvline(0, color=INK, lw=1, alpha=0.35); axa.set_xlim(-1.6, 1.6)
axa.set_xlabel("Error, lidar − predicted (m)", fontsize=FS); axa.set_ylabel("Pixel count (10$^6$)", fontsize=FS)
axb.set_xlim(0, 150); axb.set_xlabel("Relative error (%)", fontsize=FS); axb.set_ylabel("Pixel count (10$^6$)", fontsize=FS)
mil = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}")
axa.yaxis.set_major_formatter(mil); axb.yaxis.set_major_formatter(mil)

lo, hi, lines = 1e9, 0, []
for run, name, c, z in ((a.without_run, "Without SNODAS", ORANGE, 3), (a.with_run, "With SNODAS", BLUE, 4)):
    f = pd.read_csv(R + run + "/released_vs_temporal_flights.csv"); f = f[f["min16k"] == 1]
    x, y = f["released_rmse"].values, f["temporal_rmse"].values
    axc.scatter(x, y, s=52, color=c, edgecolor="white", lw=0.9, zorder=z, alpha=0.85)
    lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max()); lines.append((name, int((y < x).sum()), len(f), c))
    print(name, "better than released on", lines[-1][1], "of", len(f))
lo, hi = lo / 1.25, hi * 1.25
axc.plot([lo, hi], [lo, hi], color=INK, lw=1, alpha=0.45, zorder=1)
axc.set_xscale("log"); axc.set_yscale("log")                # flight RMSE spans 0.03 to 2.3 m
axc.set_xlim(lo, hi); axc.set_ylim(lo, hi); axc.set_box_aspect(1)
for axis in (axc.xaxis, axc.yaxis):
    axis.set_major_locator(matplotlib.ticker.FixedLocator([0.03, 0.1, 0.3, 1, 2])); axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axc.set_xlabel("Released model RMSE (m)", fontsize=FS); axc.set_ylabel("New model RMSE (m)", fontsize=FS)
axc.text(0.04, 0.97, "Flights better than released", transform=axc.transAxes, ha="left", va="top", fontsize=FSS, color=INK)
for i_, (name, k, n, c) in enumerate(lines[::-1]):
    axc.text(0.04, 0.88 - 0.09 * i_, f"{name}: {k} of {n}", transform=axc.transAxes, ha="left", va="top", fontsize=FSS, color=c)
for ax in (axa, axb, axc):
    ax.tick_params(labelsize=FSS); ax.grid(alpha=0.22); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.tight_layout(w_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"snodas_vs_nosnodas_performance.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "snodas_vs_nosnodas_performance.png")
