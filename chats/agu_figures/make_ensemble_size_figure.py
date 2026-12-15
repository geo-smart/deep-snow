"""Error against the number of models averaged, for two model families on the same test pixels
(157 tile-flights of compare_released_vs_temporal.py; snow pixels, lidar depth > 0).

Families:
- the five released deep-snow models (same architecture, different hyperparameters;
  runs/released_single/member_residuals_test.npz from scripts/temporal/released_member_predictions.py);
- four held-out variants of the new temporal model (c2, w1, r2, x1: different widths, inputs and
  sampling, not repeat seeds; runs/<run>/residuals.npz).
An ensemble is the mean of its members' predictions. Every combination of members is a dot; the
line joins the means for each size. Left: NMAD of residuals. Right: median residual (lidar -
predicted, the manuscript's sign). Also prints RMSE over all compared pixels.

  python make_ensemble_size_figure.py
"""
import itertools, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
NEW = ["c2_full_snodas", "w1_wider_snodas", "r2_deep_drop8", "x1_widest"]

z0 = np.load(R + NEW[0] + "/residuals.npz")
lidar = z0["lidar"].astype("f4"); snow = lidar > 0
new = []
for r in NEW:
    z = np.load(R + r + "/residuals.npz")
    assert np.array_equal(z["lidar"], z0["lidar"]), r        # same pixels, same order
    new.append(z["temporal"].astype("f4"))
rel = np.load(R + "released_single/member_residuals_test.npz")["members"].astype("f4")
assert rel.shape[1] == lidar.size
fam = [("Released model, five members", rel, "#7a7a7a"), ("New model, four variants", np.stack(new), "#2a6fb8")]

nmad = lambda e: 1.4826 * float(np.median(np.abs(e - np.median(e))))
res = {}
for name, M, _ in fam:
    rows = []
    for k in range(1, len(M) + 1):
        for c in itertools.combinations(range(len(M)), k):
            e = M[list(c)].mean(0)                       # mean prediction minus lidar = mean of residuals
            es = -e[snow]                                # lidar - predicted
            rows.append(dict(k=k, members=c, nmad=nmad(es), median=float(np.median(es)), rmse=float(np.sqrt(np.mean(e.astype("f8") ** 2)))))
    res[name] = rows
    for k in range(1, len(M) + 1):
        s = [r for r in rows if r["k"] == k]
        print(f"{name}  n={k}: {len(s):2d} combinations  NMAD {np.mean([r['nmad'] for r in s]):.3f} "
              f"({min(r['nmad'] for r in s):.3f}-{max(r['nmad'] for r in s):.3f})  median {np.mean([r['median'] for r in s]):+.3f}  "
              f"RMSE {np.mean([r['rmse'] for r in s]):.3f}")
json.dump({k: [{**r, "members": list(r["members"])} for r in v] for k, v in res.items()}, open(OUT + "ensemble_size_results.json", "w"), indent=1)

FS, FSS = 17, 14
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
for ax, key, lab in ((axes[0], "nmad", "NMAD of error (m)"), (axes[1], "median", "Median error, lidar − predicted (m)")):
    for (name, M, c), dx in zip(fam, (-0.06, 0.06)):
        rows = res[name]; ks = range(1, len(M) + 1)
        ax.scatter([r["k"] + dx for r in rows], [r[key] for r in rows], s=42, color=c, alpha=0.35, edgecolor="none", zorder=2)
        means = [np.mean([r[key] for r in rows if r["k"] == k]) for k in ks]
        ax.plot([k + dx for k in ks], means, color=c, lw=2.4, marker="o", ms=8, mec="white", mew=1.3, zorder=3, label=name)
    ax.set_xticks(range(1, 6)); ax.set_xlim(0.6, 5.4)
    ax.set_xlabel("Models averaged", fontsize=FS); ax.set_ylabel(lab, fontsize=FS)
    ax.tick_params(labelsize=FSS); ax.grid(alpha=0.25); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
allm = [r["median"] for v in res.values() for r in v]
axes[1].axhline(0, color="#1a1a1a", lw=1, alpha=0.4)
# same span on both axes so the flat bias is not exaggerated by its own scale
span = max(r["nmad"] for v in res.values() for r in v) - min(r["nmad"] for v in res.values() for r in v)
mid = (max(allm) + min(allm)) / 2; half = max(span, max(allm) - min(allm)) / 2 * 1.15
axes[1].set_ylim(min(mid - half, -0.005), max(mid + half, 0.005))
axes[0].legend(fontsize=FSS, frameon=False, loc="upper right")
fig.tight_layout(w_pad=3)
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"ensemble_size.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "ensemble_size.png")
