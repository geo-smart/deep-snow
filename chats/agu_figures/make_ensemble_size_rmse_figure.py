"""RMSE against the number of models averaged, single panel: companion to make_ensemble_size_figure.py,
from its saved results (ensemble_size_results.json; run that script first). RMSE is over all
compared test pixels (14.5 M, snow-free included), as in the score tables.

  python make_ensemble_size_rmse_figure.py
"""
import json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
res = json.load(open(OUT + "ensemble_size_results.json"))
COL = {"Released model, five members": "#7a7a7a", "New model, four variants": "#2a6fb8"}
FS, FSS = 17, 14
fig, ax = plt.subplots(figsize=(7.6, 5.6))
for (name, rows), dx in zip(res.items(), (-0.06, 0.06)):
    c = COL[name]; ks = sorted({r["k"] for r in rows})
    ax.scatter([r["k"] + dx for r in rows], [r["rmse"] for r in rows], s=42, color=c, alpha=0.35, edgecolor="none", zorder=2)
    means = [np.mean([r["rmse"] for r in rows if r["k"] == k]) for k in ks]
    print(name, [round(float(m), 3) for m in means])
    ax.plot([k + dx for k in ks], means, color=c, lw=2.4, marker="o", ms=8, mec="white", mew=1.3, zorder=3, label=name)
ax.set_xticks(range(1, 6)); ax.set_xlim(0.6, 5.4)
ax.set_xlabel("Models averaged", fontsize=FS); ax.set_ylabel("RMSE (m)", fontsize=FS)
ax.tick_params(labelsize=FSS); ax.grid(alpha=0.25); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(fontsize=FSS, frameon=False, loc="upper right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"ensemble_size_rmse.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "ensemble_size_rmse.png")
