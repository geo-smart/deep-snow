"""Heat map of test RMSE for the 4 x 4 context matrix (spatial context x temporal context), in the
row and column order of make_context_matrix_schematic.py. Colour follows RMSE on a red-blue scale centred on the mean of the sixteen models (red = larger
error); each cell is labelled with its value; the released single model is marked on the colour bar.

Runs m_s<spatial>_t<temporal> (40 epochs, one seed each), scored on the 157 shared test tile-flights
(runs/<run>/eval_lidar.log; RMSE over all compared pixels; --set77 uses the earlier 77 tile-flights). --metric nmad uses NMAD on snow pixels.

  python make_context_matrix_heatmap.py [--metric nmad]
"""
import argparse
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--metric", default="rmse", choices=["rmse", "nmad"])
p.add_argument("--set77", action="store_true", help="use the earlier scores on 77 tile-flights (eval_lidar_77.log)")
p.add_argument("--split", default="test", choices=["test", "val"],
               help="val: RMSE on the validation cubes at the best-validation epoch (history.jsonl); no released-model mark,\n"
                    "since the released model was trained on the validation data")
a = p.parse_args()
R = Path("/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs")
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
LEVELS = [("None", "none"), ("Engineered", "eng"), ("Natural", "nat"), ("Both", "nateng")]

V = np.zeros((4, 4)); released = None
for r, (_, s) in enumerate(LEVELS):
    for c, (_, t) in enumerate(LEVELS):
        if a.split == "val":
            import json
            h = [json.loads(l) for l in open(R / f"m_s{s}_t{t}" / "history.jsonl")]
            V[r, c] = min(h, key=lambda e: e["val_loss"])["val_rmse_m"]
            continue
        d = R / f"m_s{s}_t{t}"
        f = d / "eval_lidar_77.log" if (a.set77 and (d / "eval_lidar_77.log").exists()) else d / "eval_lidar.log"
        txt = f.read_text()
        assert ("77 tile-flights compared" if a.set77 else "157 tile-flights compared") in txt, f
        if a.metric == "rmse" and not a.set77:
            # exact values from the saved residuals, not the log's three decimals (0.6649 was logged as 0.665 and labelled 0.67)
            z = np.load(d / "residuals.npz")
            released, V[r, c] = (float(np.sqrt(np.mean(z[k].astype("f8") ** 2))) for k in ("released", "temporal"))
        elif a.metric == "rmse":
            blk = txt.split("all compared")[1].splitlines()
            released, V[r, c] = float(blk[1].split()[2]), float(blk[2].split()[2])
        else:
            blk = txt.split("depth >= 0.01 m" if a.set77 else "depth > 0 m")[1].splitlines()
            released, V[r, c] = float(blk[1].split()[4]), float(blk[2].split()[4])
print(np.round(V, 3)); print("released", released)

FS, FSS = 17, 14
INK = "#1a1a1a"
fig, ax = plt.subplots(figsize=(9.6, 7.4))
# diverging, centred on the mean of the sixteen models: blue = lower error than the mean, red = higher.
# The range is symmetric about the mean so equal departures get equal colour strength.
cmap = plt.get_cmap("RdBu_r")
mean = float(V.mean()); half = float(np.abs(V - mean).max())
vmin, vmax = mean - half, mean + half
print("mean", round(mean, 3), "range", round(vmin, 3), round(vmax, 3))
im = ax.imshow(V, cmap=cmap, vmin=vmin, vmax=vmax)
for r in range(4):
    for c in range(4):
        frac = (V[r, c] - vmin) / (vmax - vmin)
        ax.text(c, r, f"{V[r, c]:.2f}", ha="center", va="center", fontsize=FS + 3, color="white" if abs(frac - 0.5) > 0.28 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels([n for n, _ in LEVELS], fontsize=FS)
ax.set_yticks(range(4)); ax.set_yticklabels([n for n, _ in LEVELS], fontsize=FS)
ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
ax.set_xlabel("Temporal context", fontsize=FS + 2, fontweight="bold", labelpad=12)
ax.set_ylabel("Spatial context", fontsize=FS + 2, fontweight="bold", labelpad=12)
ax.tick_params(length=0)
ax.set_xticks(np.arange(-0.5, 4), minor=True); ax.set_yticks(np.arange(-0.5, 4), minor=True)
ax.grid(which="minor", color="white", lw=3); ax.tick_params(which="minor", length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.17)
cb.set_label(("Validation" if a.split == "val" else "Test") + (" RMSE (m)" if a.metric == "rmse" else " NMAD (m)"), fontsize=FS); cb.ax.tick_params(labelsize=FSS)
cb.outline.set_visible(False)
cb.ax.set_ylim(float(np.floor(V.min() * 20) / 20), vmax)   # show only the part of the scale near the data
if released is not None:
    cb.ax.axhline(released, color=INK, lw=2.2)
    cb.ax.text(-0.35, released, "Released", ha="right", va="center", fontsize=FSS - 1, color=INK, transform=cb.ax.get_yaxis_transform())
cb.ax.axhline(mean, color="#6a6a6a", lw=1.6, ls=(0, (3, 2)))
cb.ax.text(-0.35, mean, "Mean", ha="right", va="center", fontsize=FSS - 1, color="#6a6a6a", transform=cb.ax.get_yaxis_transform())
fig.tight_layout()
name = "context_matrix_heatmap" + ("" if a.metric == "rmse" else "_nmad") + ("_val" if a.split == "val" else "") + ("_77" if a.set77 else "")
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"{name}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + name + ".png")
