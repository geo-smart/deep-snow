"""RMSE of the two 120-epoch candidates by lidar snow depth class, test tiles.
Reads runs/<run>/residuals.npz (scripts/temporal/compare_released_vs_temporal.py)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
z1, z2 = np.load(R + "c1_full_nosnodas/residuals.npz"), np.load(R + "c2_full_snodas/residuals.npz")
lidar = z1["lidar"].astype("f4"); assert np.array_equal(lidar, z2["lidar"].astype("f4"))
models = [("No SNODAS", z1["temporal"].astype("f8"), "#2a6fb8"), ("With SNODAS", z2["temporal"].astype("f8"), "#2e8b6e")]
edges = [0.01, 0.5, 1, 2, 3, 4, 6]; labels = ["0–0.5", "0.5–1", "1–2", "2–3", "3–4", "4–6"]
fig, ax = plt.subplots(figsize=(8.4, 5.2)); w = 0.37
for j, (name, r, c) in enumerate(models):
    v = [np.sqrt(np.mean(r[(lidar >= lo) & (lidar < hi)] ** 2)) for lo, hi in zip(edges[:-1], edges[1:])]
    print(name, np.round(v, 3), "share of snow pixels per class:", np.round([((lidar >= lo) & (lidar < hi)).sum() / (lidar >= 0.01).sum() for lo, hi in zip(edges[:-1], edges[1:])], 3))
    x = np.arange(len(labels)) + (j - 0.5) * (w + 0.02)
    ax.bar(x, v, w, color=c, edgecolor="white", lw=1, label=name)
    for xi, vi in zip(x, v):
        ax.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=12.5, color="#1a1a1a")
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=15); ax.set_xlabel("Lidar snow depth (m)", fontsize=17)
ax.set_ylabel("RMSE (m)", fontsize=18); ax.tick_params(axis="y", labelsize=15); ax.set_ylim(0, None)
ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=15, loc="upper left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"/mnt/working/brencher/repos/deep-snow/chats/agu_figures/candidates_rmse_by_depth.{ext}", dpi=300)
