"""Permutation importance by data-source category for the released single model and a temporal run,
on the test split: rise in RMSE (m) when all inputs of a category are replaced together by those of
another sample. Day of water year is not permuted. The combined "Terrain and forest (all)" row of
the tables is left out (its parts are shown).

Reads runs/released_single/permutation_importance_categories_test.json
(scripts/temporal/permutation_importance_released.py --categories, mean of five shuffles) and
runs/<run>/permutation_importance_categories_test.json (scripts/temporal/permutation_importance.py
--split test --categories, one shuffle). Magnitudes are not strictly comparable between the two
(pixel set and choice of swap partner differ; docs/decisions/model-development-1125-1126.md).

  python make_permutation_categories.py --run f3_trainval_widest_last
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--run", default="f3_trainval_widest_last")
p.add_argument("--runs", default="/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/")
p.add_argument("--out", default="/mnt/working/brencher/repos/deep-snow/chats/agu_figures/")
a = p.parse_args()

# same colours as make_permutation_top10.py (Okabe-Ito); terrain and forest categories share grey
COL = {"SNODAS": "#D55E00", "Elevation": "#7a7a7a", "Terrain derivatives": "#7a7a7a", "Forest cover": "#7a7a7a",
       "Sentinel-2": "#0072B2", "Sentinel-1": "#CC79A7", "MODIS snow history": "#009E73", "Weather": "#E69F00"}
rel = json.load(open(f"{a.runs}/released_single/permutation_importance_categories_test.json"))
new = json.load(open(f"{a.runs}/{a.run}/permutation_importance_categories_test.json"))
tops = [("Released model", sorted(((k, v["mean"] - rel["base"]) for k, v in rel["permuted"].items() if k in COL), key=lambda t: -t[1])),
        ("New model", sorted(((k, v - new["base"]) for k, v in new["permuted"].items() if k in COL), key=lambda t: -t[1]))]
for name, t in tops:
    print(name, [(k, round(v, 3)) for k, v in t])

FS, FSS = 17, 14
n = max(len(t) for _, t in tops)
xmax = max(v for _, t in tops for _, v in t) * 1.14
fig, axes = plt.subplots(1, 2, figsize=(15, 0.62 * n + 1.3), sharex=True)
for ax, (name, t) in zip(axes, tops):
    ys = [n - 1 - i for i in range(len(t))]            # bars from the top; shorter list leaves space below
    for yi, (k, v) in zip(ys, t):
        ax.barh(yi, v, height=0.68, color=COL[k])
        ax.text(v + 0.012, yi, f"+{v:.2f}", va="center", fontsize=FSS, color="#1a1a1a")
    ax.set_yticks(ys); ax.set_yticklabels([k for k, _ in t], fontsize=FSS + 1)
    ax.set_xlim(0, xmax); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Increase in RMSE when shuffled (m)", fontsize=FS); ax.tick_params(axis="x", labelsize=FSS); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.25); ax.set_axisbelow(True)
    ax.text(0.98, 0.04, name, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS + 2, color="#1a1a1a")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
fig.tight_layout(w_pad=3)
for ext in ("png", "pdf"):
    fig.savefig(f"{a.out}/permutation_categories_released_vs_{a.run}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", f"{a.out}/permutation_categories_released_vs_{a.run}.png")
