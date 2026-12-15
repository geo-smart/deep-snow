"""How much the model relies on the observation at the prediction date and on the earlier dates
(its memory), by time-varying input category.

Bars: rise in test RMSE when a category is swapped with another sample's at the prediction date
only (earlier dates intact) or at the earlier dates only (prediction date intact). From
<run>/permutation_importance_time_test.json (permutation_importance_time.py; 157 test tile-flights).
Reliance, not value. Weather includes running totals, so its prediction-date bar already carries
part of the season.

  python make_permutation_time_figure.py [--run f3_trainval_widest_last]
"""
import argparse, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--run", default="f3_trainval_widest_last")
p.add_argument("--xmax", type=float, default=None)
a = p.parse_args()
R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
d = json.load(open(R + a.run + "/permutation_importance_time_test.json"))
base = d["base"]
rows = [(k, v["current"] - base, v["history"] - base) for k, v in d["permuted"].items() if v["all"] - base > 1e-4]
rows.sort(key=lambda r: -(r[1] + r[2]))
print(rows)

CUR, MEM, INK, GREY = "#7fb0dc", "#7b52ab", "#1a1a1a", "#6a6a6a"   # memory purple as in the architecture schematic
FS, FSS = 19, 16
fig, ax = plt.subplots(figsize=(9.2, 7.6))
y = np.arange(len(rows)); h = 0.36
cur = [r[1] for r in rows]; his = [r[2] for r in rows]
ax.barh(y - h / 2 - 0.02, cur, h, color=CUR, label="Prediction date")
ax.barh(y + h / 2 + 0.02, his, h, color=MEM, label="Earlier dates (memory)")
for yy, v in list(zip(y - h / 2 - 0.02, cur)) + list(zip(y + h / 2 + 0.02, his)):
    ax.text(v + 0.004, yy, f"{v:.2f}", ha="left", va="center", fontsize=FSS, color=INK)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=FS)
ax.invert_yaxis()
ax.set_xlabel("Increase in test RMSE when shuffled (m)", fontsize=FS, labelpad=10)
ax.set_xlim(0, a.xmax or max(cur + his) * 1.16)
ax.tick_params(axis="x", labelsize=FSS); ax.tick_params(axis="y", length=0)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.legend(fontsize=FSS, frameon=False, loc="lower right", handlelength=1.2)
fig.tight_layout()
name = "permutation_time_" + a.run
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"{name}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + name + ".png")
