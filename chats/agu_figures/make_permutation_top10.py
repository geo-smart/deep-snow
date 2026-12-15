"""Ten most relied-on inputs of the released single model and of a temporal run, by permutation
importance on the test split: rise in RMSE (m) when one input is replaced by the same input from
another sample. Day of water year is not permuted for either model.

Reads runs/released_single/permutation_importance_features_test.json
(scripts/temporal/permutation_importance_released.py, mean of five shuffles) and
runs/<run>/permutation_importance_features_test.json (scripts/temporal/permutation_importance.py
--split test --features, one shuffle). The two are not strictly comparable in magnitude (pixel set
and choice of swap partner differ; see docs/decisions/model-development-1125-1126.md).

  python make_permutation_top10.py --run f3_trainval_widest_last
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

p = argparse.ArgumentParser()
p.add_argument("--run", default="f3_trainval_widest_last")
p.add_argument("--runs", default="/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/")
p.add_argument("--out", default="/mnt/working/brencher/repos/deep-snow/chats/agu_figures/")
a = p.parse_args()

# input families, fixed colours (Okabe-Ito)
FAM = {"SNODAS": "#D55E00", "Terrain and forest": "#7a7a7a", "Sentinel-2": "#0072B2", "Sentinel-1": "#CC79A7",
       "MODIS snow history": "#009E73", "Weather": "#E69F00"}
INFO = {  # name: (label, family)
    "snodas_sd": ("SNODAS snow depth", "SNODAS"), "snodas_swe": ("SNODAS SWE", "SNODAS"),
    "elevation": ("Elevation", "Terrain and forest"), "northness": ("Northness", "Terrain and forest"),
    "slope": ("Slope", "Terrain and forest"), "curvature": ("Curvature", "Terrain and forest"),
    "eastness": ("Eastness", "Terrain and forest"), "tpi": ("Topographic position", "Terrain and forest"),
    "fcf": ("Forest cover", "Terrain and forest"),
    "blue": ("Blue", "Sentinel-2"), "s2_blue": ("Blue", "Sentinel-2"), "swir1": ("SWIR 1", "Sentinel-2"),
    "s2_swir1": ("SWIR 1", "Sentinel-2"), "ndsi": ("NDSI", "Sentinel-2"), "s2_ndsi": ("NDSI", "Sentinel-2"),
    "s2_ndvi": ("NDVI", "Sentinel-2"), "s2_nir": ("NIR", "Sentinel-2"), "s2_red": ("Red", "Sentinel-2"),
    "s2_green": ("Green", "Sentinel-2"), "s2_swir2": ("SWIR 2", "Sentinel-2"), "s2_valid": ("Sentinel-2 available", "Sentinel-2"),
    "delta_cr": ("Cross-ratio change", "Sentinel-1"), "s1_vv": ("VV backscatter", "Sentinel-1"),
    "s1_vh": ("VH backscatter", "Sentinel-1"), "s1_valid": ("Sentinel-1 available", "Sentinel-1"),
    "sdd_median": ("Median snow disappearance date", "MODIS snow history"), "modis_sc": ("MODIS snow cover", "MODIS snow history"),
    "modis_valid_frac": ("MODIS clear fraction", "MODIS snow history"),
    "cum_pr": ("Cumulative precipitation", "Weather"), "cum_sf": ("Cumulative snowfall", "Weather"),
    "cum_pdd": ("Cumulative degree-days", "Weather"), "pr": ("Precipitation", "Weather"),
}
rel = json.load(open(f"{a.runs}/released_single/permutation_importance_features_test.json"))
new = json.load(open(f"{a.runs}/{a.run}/permutation_importance_features_test.json"))
tops = [("Released model", sorted(((k, v["mean"] - rel["base"]) for k, v in rel["permuted"].items()), key=lambda t: -t[1])[:10]),
        ("New model", sorted(((k, v - new["base"]) for k, v in new["permuted"].items()), key=lambda t: -t[1])[:10])]
for name, t in tops:
    print(name, [(k, round(v, 3)) for k, v in t])

FS, FSS = 17, 14
xmax = max(v for _, t in tops for _, v in t) * 1.14
fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), sharex=True)
used = []
for ax, (name, t) in zip(axes, tops):
    y = range(len(t))[::-1]
    for yi, (k, v) in zip(y, t):
        lab, fam = INFO[k]
        ax.barh(yi, v, height=0.68, color=FAM[fam])
        ax.text(v + 0.012, yi, f"+{v:.2f}", va="center", fontsize=FSS, color="#1a1a1a")
        if fam not in used:
            used.append(fam)
    ax.set_yticks(list(y)); ax.set_yticklabels([INFO[k][0] for k, _ in t], fontsize=FSS + 1)
    ax.set_xlim(0, xmax); ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xlabel("Increase in RMSE when shuffled (m)", fontsize=FS); ax.tick_params(axis="x", labelsize=FSS); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.25); ax.set_axisbelow(True)
    ax.text(0.98, 0.04, name, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS + 2, color="#1a1a1a")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
fig.tight_layout(w_pad=3)
fig.legend(handles=[Patch(color=FAM[f], label=f) for f in FAM if f in used], loc="lower center", ncol=len(used), fontsize=FSS,
           frameon=False, bbox_to_anchor=(0.5, -0.07), handlelength=1.2, columnspacing=1.8)
for ext in ("png", "pdf"):
    fig.savefig(f"{a.out}/permutation_top10_released_vs_{a.run}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", f"{a.out}/permutation_top10_released_vs_{a.run}.png")
