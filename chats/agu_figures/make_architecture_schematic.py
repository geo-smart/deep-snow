"""Schematic of the model unrolled over time, for the "architectures" slide. No data.

Top: three dates left to right. At each date: inputs -> spatial block (a per-pixel network or a
CNN) -> memory (GRU), whose state is passed to the next date -> snow depth. The yellow layer behind
the inputs is the optional engineered context (neighbourhood terrain summaries, water-year-to-date
totals): extra input layers, no change of architecture. Bottom: the two options for the spatial
block, in the visual language of make_context_matrix_schematic.py (dark = predicted pixel, blue =
read directly, yellow = engineered, pale = not seen).

Simplification: in the CNN version the memory sits inside the U-Net at its three coarser levels
(ConvGRU); for the per-pixel networks it is a per-pixel GRU. Both are drawn as one box.

  python make_architecture_schematic.py
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch


OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
NAT, TARGET, PALE, ENG, INK, GREY = "#7fb0dc", "#1f5fa5", "#ececec", "#F2B705", "#1a1a1a", "#6a6a6a"
BOX_S, BOX_T = "#dfeaf5", "#e9e0f3"
MEM = "#7b52ab"   # memory; not yellow, which means engineered context
N, FS = 5, 17


def patch(ax, x, y, px, colours, z=3):
    """colours: N x N array of colours, [row from bottom][col]."""
    for i in range(N):
        for j in range(N):
            ax.add_patch(Rectangle((x + i * px, y + j * px), px, px, facecolor=colours[j][i], edgecolor="white", lw=0.9, zorder=z))
    ax.add_patch(Rectangle((x, y), N * px, N * px, facecolor="none", edgecolor="#b5b5b5", lw=0.8, zorder=z + 0.5))


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18", facecolor=fc, edgecolor="#8a8a8a", lw=1.2, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS - 1, color=INK, zorder=4)


def arrow(ax, p, q, color=GREY, lw=1.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, zorder=2, shrinkA=0, shrinkB=0))


uniform = lambda c: [[c] * N for _ in range(N)]
yy, xx = np.mgrid[0:N, 0:N]
field = 0.55 + 0.35 * np.sin(0.9 * xx + 0.4) * np.cos(0.7 * yy - 0.3)     # made-up depth field
depth = lambda scale: [[plt.get_cmap("Blues")(0.15 + 0.75 * scale * field[j, i]) for i in range(N)] for j in range(N)]

fig, ax = plt.subplots(figsize=(10.8, 11.6))
PX, PW = 0.5, N * 0.5
CW, BW, BH = 4.6, 3.5, 1.15
Y_IN, Y_S, Y_T, Y_OUT = 14.9, 12.5, 10.3, 6.8
SH = 0.34                                  # offset of the engineered layer behind the inputs
for c, lab in enumerate(["Earlier date", "Earlier date", "Prediction date"]):
    xc = c * CW + BW / 2
    last = c == 2
    ax.text(xc, Y_IN + PW + SH + 0.35, lab, ha="center", va="bottom", fontsize=FS, color=INK, fontweight="bold" if last else None)
    patch(ax, xc - PW / 2 + SH, Y_IN + SH, PX, uniform(ENG), z=1)
    patch(ax, xc - PW / 2, Y_IN, PX, uniform(NAT), z=3)
    arrow(ax, (xc, Y_IN - 0.12), (xc, Y_S + BH + 0.1))
    box(ax, xc - BW / 2, Y_S, BW, BH, "Spatial block", BOX_S)
    arrow(ax, (xc, Y_S - 0.1), (xc, Y_T + BH + 0.1))
    box(ax, xc - BW / 2, Y_T, BW, BH, "Memory (GRU)", BOX_T)
    arrow(ax, (xc, Y_T - 0.1), (xc, Y_OUT + PW + 0.12))
    patch(ax, xc - PW / 2, Y_OUT, PX, depth(0.55 + 0.2 * c))
    if last:
        ax.add_patch(Rectangle((xc - PW / 2 - 0.12, Y_OUT - 0.12), PW + 0.24, PW + 0.24, facecolor="none", edgecolor=TARGET, lw=2.6, zorder=5))
    if c:
        arrow(ax, ((c - 1) * CW + BW + 0.1, Y_T + BH / 2), (c * CW - 0.1, Y_T + BH / 2), color=MEM, lw=3.0)
arrow(ax, (-1.1, Y_T + BH / 2), (-0.1, Y_T + BH / 2), color=MEM, lw=3.0)
ax.text(-1.25, Y_T + BH / 2, "…", ha="right", va="center", fontsize=FS + 4, color=MEM)
XL = -0.9
ax.text(XL, Y_IN + PW / 2 + 0.55, "Inputs", ha="right", va="center", fontsize=FS, color=INK)
ax.text(XL, Y_IN + PW / 2 - 0.45, "engineered inputs", ha="right", va="center", fontsize=FS - 3.5, color=GREY)
ax.text(XL, Y_IN + PW / 2 - 1.05, "(optional)", ha="right", va="center", fontsize=FS - 3.5, color=GREY)
ax.add_patch(Rectangle((XL - 4.15, Y_IN + PW / 2 - 0.68), 0.46, 0.46, facecolor=ENG, edgecolor="white", lw=0.9))
ax.text(XL, Y_OUT + PW / 2, "Snow depth", ha="right", va="center", fontsize=FS, color=INK)

# bottom: the two spatial options, side by side
xl, xr = XL - 4.6, 2 * CW + BW + 0.4
ax.plot([xl, xr], [5.75, 5.75], color="#cfcfcf", lw=1.2)
ax.text(xl, 5.0, "Spatial block: two options", ha="left", va="center", fontsize=FS, color=INK, fontweight="bold")
IPX = 0.5; IW = N * IPX
opts = [("Per-pixel network", "one pixel in", [[TARGET if (i == 2 and j == 2) else PALE for i in range(N)] for j in range(N)]),
        ("CNN", "neighbouring pixels in", [[TARGET if (i == 2 and j == 2) else NAT for i in range(N)] for j in range(N)])]
for (title, sub, cols_in), x0 in zip(opts, (xl + 0.6, xl + 0.6 + (xr - xl) / 2)):
    y = 0.5
    ax.text(x0, y + IW + 0.95, title, ha="left", va="bottom", fontsize=FS, color=INK)
    ax.text(x0, y + IW + 0.33, sub, ha="left", va="bottom", fontsize=FS - 3.5, color=GREY)
    patch(ax, x0, y, IPX, cols_in)
    arrow(ax, (x0 + IW + 0.25, y + IW / 2), (x0 + IW + 1.55, y + IW / 2))
    ax.add_patch(Rectangle((x0 + IW + 1.8, y + IW / 2 - 0.42), 0.84, 0.84, facecolor=plt.get_cmap("Blues")(0.75), edgecolor="#8a8a8a", lw=1.0, zorder=3))
    ax.text(x0 + IW + 2.22, y + IW / 2 - 0.62, "depth", ha="center", va="top", fontsize=FS - 3.5, color=GREY)

ax.set_xlim(xl - 0.3, xr + 0.3); ax.set_ylim(0.0, Y_IN + PW + SH + 1.4)
ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"architecture_schematic.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "architecture_schematic.png")
