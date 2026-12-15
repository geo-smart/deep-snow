"""Test RMSE of the four natural-context models: no context, spatial only, temporal only, both
(m_snone_tnone, m_snat_tnone, m_snone_tnat, m_snat_tnat; no engineered context; 40 epochs, one seed
each). The natural-context version of make_context_matrix_rmse_barplot.py, which uses the models
with natural and engineered context together.

RMSE over all compared pixels of the 157 shared test tile-flights (runs/<run>/residuals.npz). Same
y axis as the other context bar plots.

  python make_context_rmse_barplot_natural.py
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
runs = [("m_snone_tnone", "No spatial or\ntemporal context"), ("m_snat_tnone", "Spatial\ncontext only"),
        ("m_snone_tnat", "Temporal\ncontext only"), ("m_snat_tnat", "Spatial and\ntemporal context")]
vals = []
for r, _ in runs:
    z = np.load(R + r + "/residuals.npz"); e = z["temporal"].astype("f8"); vals.append(np.sqrt(np.mean(e ** 2)))
    print(r, "%.4f" % vals[-1], len(e))
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.bar(range(4), vals, width=0.55, color="#7fa8d1", edgecolor="#2f5d8a", lw=1.2)
for x, v in enumerate(vals):
    ax.text(x, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=17, color="#1a1a1a")
ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in runs], fontsize=15)
ax.set_ylabel("RMSE (m)", fontsize=18); ax.tick_params(axis="y", labelsize=15)
ax.set_ylim(0, 0.765); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"/mnt/working/brencher/repos/deep-snow/chats/agu_figures/context_rmse_barplot_natural.{ext}", dpi=300)
print("wrote context_rmse_barplot_natural.png")
