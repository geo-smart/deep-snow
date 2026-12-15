"""Test-tile performance of the two 120-epoch candidates (without and with SNODAS) against the
released single model. Reads runs/<run>/residuals.npz (predicted - lidar and lidar depth for every
compared pixel on the 77 shared test tile-flights; scripts/temporal/compare_released_vs_temporal.py)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
z1, z2 = np.load(R + "c1_full_nosnodas/residuals.npz"), np.load(R + "c2_full_snodas/residuals.npz")
lidar = z1["lidar"].astype("f4")
models = [("Released\nmodel", z1["released"].astype("f4"), "#8c8c8c"), ("New model,\nno SNODAS", z1["temporal"].astype("f4"), "#2a6fb8"),
          ("New model,\nwith SNODAS", z2["temporal"].astype("f4"), "#2e8b6e")]
snow = lidar >= 0.01
nmad = lambda e: 1.4826 * np.median(np.abs(e - np.median(e)))
stats = {"NMAD (m)": [nmad(r[snow]) for _, r, _ in models], "RMSE (m)": [np.sqrt(np.mean(r.astype("f8") ** 2)) for _, r, _ in models],
         "Median bias (m)": [np.median(r[snow]) for _, r, _ in models]}
for k, v in stats.items():
    print(k, [round(float(x), 3) for x in v])

# figure 1: summary bars
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
for ax, (name, vals) in zip(axes, stats.items()):
    ax.bar(range(3), vals, width=0.55, color=[c for *_, c in models], edgecolor="white", lw=1)
    for x, v in enumerate(vals):
        ax.text(x, v + (0.008 if v >= 0 else -0.004), f"{v:.2f}".replace("-", "−"), ha="center", va="bottom" if v >= 0 else "top", fontsize=15, color="#1a1a1a")
    ax.set_xticks(range(3)); ax.set_xticklabels([n for n, *_ in models], fontsize=12.5)
    ax.set_ylabel(name, fontsize=17); ax.tick_params(axis="y", labelsize=13); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    if min(vals) < 0:
        ax.axhline(0, color="#1a1a1a", lw=1); ax.set_ylim(min(vals) - 0.03, 0.03); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
    else:
        ax.set_ylim(0, max(vals) * 1.17)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.tight_layout(w_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"candidates_summary_barplot.{ext}", dpi=300)

# figure 2: predicted against lidar depth, density
fig, axes = plt.subplots(1, 3, figsize=(14, 4.9), sharex=True, sharey=True)
bins = np.arange(0, 8.05, 0.1)
for ax, (name, r, _) in zip(axes, models):
    h = ax.hist2d(lidar[snow], (lidar + r)[snow], bins=[bins, bins], cmap="magma_r", norm=LogNorm(vmin=10, vmax=3e5))
    ax.plot([0, 8], [0, 8], color="#1a1a1a", lw=1, alpha=0.5)
    ax.set_title(name.replace("\n", " "), fontsize=16); ax.set_xlabel("Lidar snow depth (m)", fontsize=15); ax.tick_params(labelsize=13)
    ax.set_aspect("equal"); ax.set_xticks(range(0, 9, 2)); ax.set_yticks(range(0, 9, 2))
axes[0].set_ylabel("Predicted snow depth (m)", fontsize=15)
fig.tight_layout()
cb = fig.colorbar(h[3], ax=axes, fraction=0.018, pad=0.015); cb.set_label("Pixels", fontsize=14); cb.ax.tick_params(labelsize=12)
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"candidates_predicted_vs_lidar.{ext}", dpi=250, bbox_inches="tight")

# figure 3: bias and spread by lidar depth
edges = [0.01, 0.5, 1, 2, 3, 4, 6]; labels = ["0–0.5", "0.5–1", "1–2", "2–3", "3–4", "4–6"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
w = 0.26
for j, (name, r, c) in enumerate(models):
    med = [np.median(r[(lidar >= lo) & (lidar < hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
    sp = [nmad(r[(lidar >= lo) & (lidar < hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
    print(name.replace("\n", " "), "median by depth", np.round(med, 2), "NMAD by depth", np.round(sp, 2))
    x = np.arange(len(labels)) + (j - 1) * (w + 0.01)
    axes[0].bar(x, med, w, color=c, edgecolor="white", lw=0.8, label=name.replace("\n", " ")); axes[1].bar(x, sp, w, color=c, edgecolor="white", lw=0.8)
axes[0].axhline(0, color="#1a1a1a", lw=1); axes[0].set_ylabel("Median bias (m)", fontsize=17); axes[1].set_ylabel("NMAD (m)", fontsize=17)
axes[0].legend(frameon=False, fontsize=13, loc="lower left")
for ax in axes:
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=13); ax.set_xlabel("Lidar snow depth (m)", fontsize=15)
    ax.tick_params(axis="y", labelsize=13); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout(w_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"candidates_by_depth_barplot.{ext}", dpi=300)
