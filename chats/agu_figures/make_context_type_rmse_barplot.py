import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
runs = [("m_seng_teng", "Engineered\ncontext only"), ("m_snat_tnat", "Natural\ncontext only"),
        ("m_snateng_tnateng", "Natural and\nengineered context")]
vals = []
for r, _ in runs:
    z = np.load(R + r + "/residuals.npz"); e = z["temporal"].astype("f8"); vals.append(np.sqrt(np.mean(e ** 2)))
    print(r, "%.3f" % vals[-1], len(e))
fig, ax = plt.subplots(figsize=(7.4, 5.2))
b = ax.bar(range(len(vals)), vals, width=0.55, color="#7fa8d1", edgecolor="#2f5d8a", lw=1.2)
for x, v in enumerate(vals):
    ax.text(x, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=17, color="#1a1a1a")
ax.set_xticks(range(len(vals))); ax.set_xticklabels([l for _, l in runs], fontsize=15)
ax.set_ylabel("RMSE (m)", fontsize=18); ax.tick_params(axis="y", labelsize=15)
ax.set_ylim(0, 0.765)  # same axis as make_context_matrix_rmse_barplot.py (its maximum x 1.15); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"/mnt/working/brencher/repos/deep-snow/chats/agu_figures/context_type_rmse_barplot.{ext}", dpi=300)
