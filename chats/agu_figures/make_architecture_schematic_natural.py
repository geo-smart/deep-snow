"""Schematic of the four architectures of the 2 x 2 natural-context experiment. No data, and no
engineered context (the simpler first version of make_architecture_schematic.py).

Rows: how a date is read (per-pixel network = MLP, or CNN). Columns: without or with memory (GRU),
whose state is passed from date to date. Dark = predicted pixel, blue = seen, pale = not seen.

Simplification: in the CNN version the memory sits inside the U-Net at its three coarser levels
(ConvGRU); for the per-pixel network it is a per-pixel GRU. Both are drawn as one box.

  python make_architecture_schematic_natural.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
NAT, TARGET, PALE, INK, GREY = "#7fb0dc", "#1f5fa5", "#ececec", "#1a1a1a", "#6a6a6a"
BOX_S, BOX_T, MEM = "#dfeaf5", "#e9e0f3", "#7b52ab"
N, FS = 5, 19
PX = 0.4; PW = N * PX
BW, BH = 2.3, 1.0


def patch(ax, xc, y, cnn, last):
    for i in range(N):
        for j in range(N):
            centre = i == 2 and j == 2
            col = (TARGET if last else NAT) if centre else NAT if cnn else PALE
            ax.add_patch(Rectangle((xc - PW / 2 + i * PX, y + j * PX), PX, PX, facecolor=col, edgecolor="white", lw=0.8, zorder=3))
    ax.add_patch(Rectangle((xc - PW / 2, y), PW, PW, facecolor="none", edgecolor="#b5b5b5", lw=0.8, zorder=4))


def box(ax, xc, y, text, fc):
    ax.add_patch(FancyBboxPatch((xc - BW / 2, y), BW, BH, boxstyle="round,pad=0.02,rounding_size=0.18", facecolor=fc, edgecolor="#8a8a8a", lw=1.2, zorder=3))
    ax.text(xc, y + BH / 2, text, ha="center", va="center", fontsize=FS - 2, color=INK, zorder=4)


def arrow(ax, p, q, color=GREY, lw=1.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, zorder=2, shrinkA=0, shrinkB=0))


def cell(ax, xs, y0, cnn, memory, labels):
    """xs: x centres of the date columns (the last is the prediction date); y0: bottom of the cell."""
    y_in, y_s, y_t, y_out = y0 + 5.9, y0 + 4.0, y0 + 2.2, y0 + 0.3
    for k, xc in enumerate(xs):
        last = k == len(xs) - 1
        patch(ax, xc, y_in, cnn, last)
        arrow(ax, (xc, y_in - 0.1), (xc, y_s + BH + 0.08))
        box(ax, xc, y_s, "CNN" if cnn else "MLP", BOX_S)
        if memory:
            arrow(ax, (xc, y_s - 0.08), (xc, y_t + BH + 0.08))
            box(ax, xc, y_t, "GRU", BOX_T)
            if k:
                arrow(ax, (xs[k - 1] + BW / 2 + 0.06, y_t + BH / 2), (xc - BW / 2 - 0.06, y_t + BH / 2), color=MEM, lw=3.0)
            else:
                arrow(ax, (xc - BW / 2 - 0.75, y_t + BH / 2), (xc - BW / 2 - 0.06, y_t + BH / 2), color=MEM, lw=3.0)
                ax.text(xc - BW / 2 - 0.85, y_t + BH / 2, "…", ha="right", va="center", fontsize=FS + 2, color=MEM)
        if last:
            arrow(ax, (xc, (y_t if memory else y_s) - 0.08), (xc, y_out + 0.9 + 0.1))
            ax.add_patch(Rectangle((xc - 0.45, y_out), 0.9, 0.9, facecolor=TARGET, edgecolor="white", lw=0.9, zorder=3))
            ax.text(xc + 0.7, y_out + 0.45, "Snow depth", ha="left", va="center", fontsize=FS - 4, color=GREY)
        if labels:
            ax.text(xc, y_in + PW + 0.25, "Prediction\ndate" if last else "Earlier\ndate", ha="center", va="bottom", fontsize=FS - 4,
                    color=INK if last else GREY, linespacing=1.05)


fig, ax = plt.subplots(figsize=(11.0, 11.4))
X0 = [2.0]                      # no memory: the prediction date only
X1 = [8.6, 11.8, 15.0]          # memory: three dates
RH = 9.6                        # row height
for r, cnn in enumerate((False, True)):
    y0 = -r * RH
    cell(ax, X0, y0, cnn, False, r == 0)
    cell(ax, X1, y0, cnn, True, r == 0)
    ax.text(-0.3, y0 + 4.5, "CNN" if cnn else "Per-pixel\nnetwork\n(MLP)", ha="right", va="center", fontsize=FS, color=INK)
ytop = 5.9 + PW + 1.75
ax.text(X0[0], ytop, "No memory", ha="center", va="bottom", fontsize=FS + 2, color=INK, fontweight="bold")
ax.text(X1[1], ytop, "Memory", ha="center", va="bottom", fontsize=FS + 2, color=INK, fontweight="bold")
ax.plot([5.6, 5.6], [-RH, ytop + 0.8], color="#d5d5d5", lw=1.2)
ax.plot([-3.2, 17.9], [-0.7, -0.7], color="#d5d5d5", lw=1.2)
ax.set_xlim(-3.4, 18.1); ax.set_ylim(-RH - 0.1, ytop + 1.3)
ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"architecture_schematic_natural.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "architecture_schematic_natural.png")
