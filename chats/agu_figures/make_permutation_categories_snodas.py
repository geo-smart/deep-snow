"""Permutation importance by data-source category for the final model with SNODAS (f3) and without
it (n1), on the test split (157 tile-flights): rise in RMSE (m) when all inputs of a category are
replaced together by those of another sample.

Reads runs/<run>/permutation_importance_categories_test.json for both runs
(scripts/temporal/permutation_importance.py --split test --categories). The combined "Terrain and
forest (all)" row is left out (its parts are shown). The weather category of the SNODAS-free model
has four more inputs (srad, tmean, pdd, sf restored). Reliance, not value.

  python make_permutation_categories_snodas.py
"""
import argparse, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--with-run", default="f3_trainval_widest_last")
p.add_argument("--without-run", default="n1_trainval_widest_nosnodas_last")
a = p.parse_args()
R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
ORDER = ["SNODAS", "Weather", "Sentinel-2", "MODIS snow history", "Elevation", "Terrain derivatives", "Sentinel-1", "Forest cover"]


def load(run):
    d = json.load(open(R + run + "/permutation_importance_categories_test.json"))
    return {k: d["permuted"][k] - d["base"] for k in ORDER}


w, wo = load(a.with_run), load(a.without_run)
for k in ORDER:
    print(f"{k:22s} {w[k]:+.3f} {wo[k]:+.3f}")

CW, CWO, INK, GREY = "#1f5fa5", "#E07B39", "#1a1a1a", "#6a6a6a"
FS, FSS = 19, 16
fig, ax = plt.subplots(figsize=(14.0, 7.6))
y = np.arange(len(ORDER)); h = 0.36
for off, vals, col, lab in ((-h / 2 - 0.02, w, CW, "With SNODAS"), (h / 2 + 0.02, wo, CWO, "Without SNODAS")):
    v = [vals[k] for k in ORDER]
    ax.barh(y + off, v, h, color=col, label=lab)
    for yy, x, k in zip(y + off, v, ORDER):
        if k == "SNODAS" and x < 1e-4:
            ax.text(0.008, yy, "not an input", ha="left", va="center", fontsize=FSS - 1, color=GREY)
        else:
            ax.text(x + 0.008, yy, f"{x:.2f}", ha="left", va="center", fontsize=FSS, color=INK)
ax.set_yticks(y); ax.set_yticklabels(ORDER, fontsize=FS); ax.invert_yaxis()
ax.set_xlabel("Increase in test RMSE when shuffled (m)", fontsize=FS, labelpad=10)
ax.set_xlim(0, max(max(w.values()), max(wo.values())) * 1.14)
ax.tick_params(axis="x", labelsize=FSS); ax.tick_params(axis="y", length=0)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.legend(fontsize=FSS, frameon=False, loc="lower right", handlelength=1.2)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"permutation_categories_with_vs_without_snodas.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "permutation_categories_with_vs_without_snodas.png")
