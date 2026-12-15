"""Heat map of test RMSE for the 2 x 2 natural-context experiment (without / with spatial context x
without / with temporal context). The simpler first version of make_context_matrix_heatmap.py: the
four models that use no engineered context (m_snone_tnone, m_snone_tnat, m_snat_tnone, m_snat_tnat;
40 epochs, one seed each).

RMSE over all compared pixels of the 157 shared test tile-flights, computed from
runs/<run>/residuals.npz (as make_context_rmse_barplot_natural.py, so the labels agree). Colour:
red-blue scale centred on the mean of the four (red = larger error), symmetric. The released single
model is marked on the colour bar.

  python make_context_heatmap_natural.py            # with colour bar -> context_heatmap_natural
  python make_context_heatmap_natural.py --plain    # no colour bar, "m" after each value -> context_heatmap_natural_plain
"""
import sys
import numpy as np, matplotlib
PLAIN = "--plain" in sys.argv
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
LEVELS = [("Without", "none"), ("With", "nat")]
rmse = lambda e: float(np.sqrt(np.mean(e.astype("f8") ** 2)))
V = np.zeros((2, 2))
for r, (_, s) in enumerate(LEVELS):
    for c, (_, t) in enumerate(LEVELS):
        z = np.load(R + f"m_s{s}_t{t}/residuals.npz")
        assert len(z["temporal"]) == 14514237
        V[r, c] = rmse(z["temporal"]); released = rmse(z["released"])
print(np.round(V, 4), "released", round(released, 4))

FS, FSS, INK = 19, 16, "#1a1a1a"
fig, ax = plt.subplots(figsize=(6.9, 6.6) if PLAIN else (8.6, 6.6))
mean = float(V.mean()); half = float(np.abs(V - mean).max())
vmin, vmax = mean - half, mean + half
im = ax.imshow(V, cmap="RdBu_r", vmin=vmin, vmax=vmax)
for r in range(2):
    for c in range(2):
        frac = (V[r, c] - vmin) / (vmax - vmin)
        ax.text(c, r, f"{V[r, c]:.2f}" + (" m" if PLAIN else ""), ha="center", va="center", fontsize=FS + 7, color="white" if abs(frac - 0.5) > 0.28 else INK)
ax.set_xticks(range(2)); ax.set_xticklabels([n for n, _ in LEVELS], fontsize=FS)
ax.set_yticks(range(2)); ax.set_yticklabels([n for n, _ in LEVELS], fontsize=FS, rotation=90, va="center")
ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
ax.set_xlabel("Temporal context", fontsize=FS + 2, fontweight="bold", labelpad=12)
ax.set_ylabel("Spatial context", fontsize=FS + 2, fontweight="bold", labelpad=12)
ax.tick_params(length=0)
ax.set_xticks([0.5], minor=True); ax.set_yticks([0.5], minor=True)
ax.grid(which="minor", color="white", lw=4); ax.tick_params(which="minor", length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
if not PLAIN:
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.2)
    cb.set_label("Test RMSE (m)", fontsize=FS); cb.ax.tick_params(labelsize=FSS); cb.outline.set_visible(False)
    cb.ax.set_ylim(min(vmin, released) - 0.004, vmax)
    cb.ax.axhline(released, color=INK, lw=2.2)
    cb.ax.text(-0.35, released, "Released", ha="right", va="center", fontsize=FSS - 1, color=INK, transform=cb.ax.get_yaxis_transform())
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"context_heatmap_natural{'_plain' if PLAIN else ''}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + f"context_heatmap_natural{'_plain' if PLAIN else ''}.png")
