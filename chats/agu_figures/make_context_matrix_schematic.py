"""Schematic of the 4 x 4 experiment matrix (spatial context x temporal context): one pictogram per
model showing what it can see. No data.

Each pictogram: two earlier dates (small 5 x 5 patches, top) and the prediction date (large 5 x 5
patch, below). Blue = natural context, read directly by the model (the dark centre pixel is the one
being predicted). Yellow = engineered context: at the prediction date, the ring of pixels around the
centre (neighbourhood terrain summaries); at the earlier dates, the pixels whose water-year-to-date
totals the model receives. A pixel with both is split into a blue and a yellow triangle. Pale = not
seen. At earlier dates the footprint is the centre pixel, or the whole patch when the model reads
neighbouring pixels (spatial context natural or both).

  python make_context_matrix_schematic.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
NAT, TARGET, PALE, ENG, INK, GREY = "#7fb0dc", "#1f5fa5", "#ececec", "#F2B705", "#1a1a1a", "#6a6a6a"
LEVELS = ["None", "Engineered", "Natural", "Both"]
N = 5
PX = 0.46                           # pixel size of the earlier dates (prediction date: 1)
GAP = 0.4
W = N * 1.0                         # pictogram width (two small patches side by side fill it)
H = N * 1.0 + GAP + N * PX          # pictogram height
CW, CH = W + 2.0, H + 1.5           # spacing


def pixel(ax, x, y, s, nat, eng, target=False):
    if target:
        ax.add_patch(Rectangle((x, y), s, s, facecolor=TARGET, edgecolor="white", lw=0.9, zorder=3))
    elif nat and eng:
        ax.add_patch(Polygon([(x, y), (x + s, y), (x, y + s)], closed=True, facecolor=NAT, edgecolor="none", zorder=3))
        ax.add_patch(Polygon([(x + s, y), (x + s, y + s), (x, y + s)], closed=True, facecolor=ENG, edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((x, y), s, s, facecolor="none", edgecolor="white", lw=0.9, zorder=4))
    else:
        ax.add_patch(Rectangle((x, y), s, s, facecolor=NAT if nat else ENG if eng else PALE, edgecolor="white", lw=0.9, zorder=3))


def pictogram(ax, x0, y0, spatial, temporal):
    """y0 = bottom of the prediction-date patch."""
    s_nat, s_eng = spatial in ("Natural", "Both"), spatial in ("Engineered", "Both")
    t_nat, t_eng = temporal in ("Natural", "Both"), temporal in ("Engineered", "Both")
    c = N // 2
    for i in range(N):
        for j in range(N):
            centre = i == c and j == c
            ring = max(abs(i - c), abs(j - c)) == 1
            pixel(ax, x0 + i, y0 + j, 1.0, s_nat, s_eng and ring, target=centre)
            foot = centre or s_nat                       # pixels whose history could be seen
            for k in range(2):
                xs = x0 + k * (W - N * PX)               # left and right small patch
                pixel(ax, xs + i * PX, y0 + N + GAP + j * PX, PX, t_nat and foot, t_eng and foot)
    ax.add_patch(Rectangle((x0, y0), N, N, facecolor="none", edgecolor="#b5b5b5", lw=0.8, zorder=5))
    for k in range(2):
        ax.add_patch(Rectangle((x0 + k * (W - N * PX), y0 + N + GAP), N * PX, N * PX, facecolor="none", edgecolor="#b5b5b5", lw=0.8, zorder=5))


FS = 17
fig, ax = plt.subplots(figsize=(10.6, 11.2))
for r, sp in enumerate(LEVELS):
    for c_, tp in enumerate(LEVELS):
        pictogram(ax, c_ * CW, -r * CH, sp, tp)
top = H + 0.5
for c_, tp in enumerate(LEVELS):
    ax.text(c_ * CW + W / 2, top, tp, ha="center", va="bottom", fontsize=FS, color=INK)
for r, sp in enumerate(LEVELS):
    ax.text(-0.9, -r * CH + H / 2, sp, ha="right", va="center", fontsize=FS, color=INK)
ax.text(1.5 * CW + W / 2, top + 1.6, "Temporal context", ha="center", va="bottom", fontsize=FS + 2, color=INK, fontweight="bold")
ax.text(-7.4, -1.5 * CH + H / 2, "Spatial context", ha="center", va="center", fontsize=FS + 2, color=INK, fontweight="bold", rotation=90)
# key
yk = -3 * CH - 1.9
xk = 0.0
for col, lab in ((TARGET, "Predicted pixel"), (NAT, "Natural: seen directly"), (ENG, "Engineered: summary")):
    ax.add_patch(Rectangle((xk, yk), 0.9, 0.9, facecolor=col, edgecolor="white", lw=0.9))
    ax.text(xk + 1.25, yk + 0.45, lab, ha="left", va="center", fontsize=FS - 3.5, color=INK)
    xk += 1.25 + 0.36 * len(lab) + 0.9
ax.text(0.0, yk - 1.1, "Small patches: earlier dates.  Large patch: prediction date.", ha="left", va="center", fontsize=FS - 3.5, color=GREY)
ax.set_xlim(-8.3, 3 * CW + W + 0.4); ax.set_ylim(yk - 1.9, top + 3.2)
ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"context_matrix_schematic.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "context_matrix_schematic.png")
