"""Schematic of the 2 x 2 natural-context experiment (spatial context x temporal context): one
pictogram per model showing what it can see. No data. The simpler first version of
make_context_matrix_schematic.py, without engineered context.

Each pictogram: two earlier dates (small 5 x 5 patches, top) and the prediction date (large 5 x 5
patch, below). Dark = the pixel being predicted; blue = seen by the model; pale = not seen.

  python make_context_schematic_natural.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
NAT, TARGET, PALE, INK, GREY = "#7fb0dc", "#1f5fa5", "#ececec", "#1a1a1a", "#6a6a6a"
LEVELS = ["Without", "With"]
N, PX, GAP = 5, 0.46, 0.4
W = N * 1.0
H = N * 1.0 + GAP + N * PX
CW, CH = W + 1.6, H + 1.3


def pictogram(ax, x0, y0, spatial, temporal):
    c = N // 2
    for i in range(N):
        for j in range(N):
            centre = i == c and j == c
            ax.add_patch(Rectangle((x0 + i, y0 + j), 1, 1, facecolor=TARGET if centre else NAT if spatial else PALE, edgecolor="white", lw=0.9, zorder=3))
            seen = temporal and (centre or spatial)
            for k in range(2):
                xs = x0 + k * (W - N * PX)
                ax.add_patch(Rectangle((xs + i * PX, y0 + N + GAP + j * PX), PX, PX, facecolor=NAT if seen else PALE, edgecolor="white", lw=0.9, zorder=3))
    ax.add_patch(Rectangle((x0, y0), N, N, facecolor="none", edgecolor="#b5b5b5", lw=0.8, zorder=5))
    for k in range(2):
        ax.add_patch(Rectangle((x0 + k * (W - N * PX), y0 + N + GAP), N * PX, N * PX, facecolor="none", edgecolor="#b5b5b5", lw=0.8, zorder=5))


FS = 19
fig, ax = plt.subplots(figsize=(9.0, 9.6))
for r, sp in enumerate(LEVELS):
    for c_, tp in enumerate(LEVELS):
        pictogram(ax, c_ * CW, -r * CH, sp == "With", tp == "With")
top = H + 0.35
for c_, tp in enumerate(LEVELS):
    ax.text(c_ * CW + W / 2, top, tp, ha="center", va="bottom", fontsize=FS, color=INK)
for r, sp in enumerate(LEVELS):
    ax.text(-0.6, -r * CH + H / 2, sp, ha="right", va="center", fontsize=FS, color=INK)
ax.text(0.5 * CW + W / 2, top + 1.0, "Temporal context", ha="center", va="bottom", fontsize=FS + 2, color=INK, fontweight="bold")
ax.text(-3.9, -0.5 * CH + H / 2, "Spatial context", ha="center", va="center", fontsize=FS + 2, color=INK, fontweight="bold", rotation=90)
yk = -CH - 1.3
xk = 0.0
for col, lab, dx in ((TARGET, "Predicted pixel", 5.3), (NAT, "Seen by the model", 0)):
    ax.add_patch(Rectangle((xk, yk), 0.6, 0.6, facecolor=col, edgecolor="white", lw=0.9))
    ax.text(xk + 0.85, yk + 0.3, lab, ha="left", va="center", fontsize=FS - 4, color=INK)
    xk += dx
ax.text(0.0, yk - 0.75, "Small patches: earlier dates.  Large patch: prediction date.", ha="left", va="center", fontsize=FS - 4, color=GREY)
ax.set_xlim(-4.6, CW + W + 0.3); ax.set_ylim(yk - 1.3, top + 2.1)
ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"context_schematic_natural.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "context_schematic_natural.png")
