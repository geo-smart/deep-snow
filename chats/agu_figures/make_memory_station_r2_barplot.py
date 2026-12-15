"""Station median R2 (83 station-years on test tiles) for each level of spatial context, without
and with memory. Reads runs/<run>/snotel_station_years.csv."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
levels = [("none", "No spatial\ncontext"), ("eng", "Engineered"), ("nat", "Natural"), ("nateng", "Natural and\nengineered")]
C_NO, C_MEM = "#d9722c", "#2a6fb8"
no, mem = [], []
for s, _ in levels:
    for t, out in (("none", no), ("nat", mem)):
        d = pd.read_csv(f"{R}m_s{s}_t{t}/snotel_station_years.csv"); out.append(d.temporal_r2.median())
        print(f"m_s{s}_t{t}: median R2 {out[-1]:+.3f} over {len(d)} station-years")
x = np.arange(4); w = 0.36
fig, ax = plt.subplots(figsize=(8, 5.2))
b1 = ax.bar(x - w / 2 - 0.01, no, w, color=C_NO, edgecolor="white", lw=1, label="No memory")
b2 = ax.bar(x + w / 2 + 0.01, mem, w, color=C_MEM, edgecolor="white", lw=1, label="Memory")
for xs, vals in ((x - w / 2 - 0.01, no), (x + w / 2 + 0.01, mem)):
    for xi, v in zip(xs, vals):
        ax.text(xi, v + (0.02 if v >= 0 else -0.02), f"{v:.2f}".replace("-", "\u2212"), ha="center", va="bottom" if v >= 0 else "top", fontsize=14, color="#1a1a1a")
ax.axhline(0, color="#1a1a1a", lw=1)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in levels], fontsize=15)
ax.set_ylabel("Station median R²", fontsize=18); ax.tick_params(axis="y", labelsize=15)
ax.set_ylim(min(no + mem) - 0.14, 1.0); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=15, loc="lower right")
for sp in ("top", "right", "bottom"):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="x", length=0)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"/mnt/working/brencher/repos/deep-snow/chats/agu_figures/memory_station_r2_barplot.{ext}", dpi=300)
