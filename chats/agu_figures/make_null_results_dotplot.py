"""Null results on one axis: change in test mean absolute error (MAE) of each experiment relative to
the baseline it was compared with, in percent (negative = better), with a band for seed-to-seed
variation and, for scale, the changes that did help.

The experiments were not run on one footing, hence a relative axis:
- Single-date model experiments (2026-10; matched scalar baseline of scripts/experiments/, MAE on
  snow pixels of data/test_tiles): chats/03_results_prior_pred_sd.md, 04_results_ordinal_regression.md,
  05_results_gan.md; texture-matching loss from the session export chats/add_preceeding_prediction.chat
  (no results file was written for it).
- Temporal model experiments (2026-11; MAE on all compared test pixels, from each run's
  released_vs_temporal_flights.csv or eval_lidar.log): docs/decisions/model-development-1125-1126.md,
  seed-snodas-experiment.md.
Seed band: three seeds of one temporal configuration (memory only), MAE 0.287 / 0.314 / 0.298 m,
i.e. -4.3% to +4.7% about their mean.

Values are typed in below with their sources; nothing is recomputed here.

  python make_null_results_dotplot.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
pct = lambda new, base: 100 * (new / base - 1)
# (group, label, percent change in MAE or None when there is no test score, note for the None case)
ROWS = [
    ("Regression via classification", "Binned depth, cross-entropy", pct(0.3511, 0.3394), ""),           # 04_results
    ("Alternative architectures", "Wider network (48–384)", pct(0.2421, 0.2418), ""),                  # w1 vs c2
    ("Alternative architectures", "Widest network (64–512)", pct(0.2366, 0.2418), ""),                 # x1 vs c2 (also 8 inputs dropped)
    ("Alternative architectures", "Deeper network", None, "no change on validation"),                   # d1, stopped at epoch 20
    ("Additional inputs", "Previous prediction as input", pct(0.3808, 0.3410), ""),                    # 03_results
    ("Additional inputs", "Season weather totals", pct((0.304 + 0.307) / 2, (0.287 + 0.314 + 0.298) / 3), ""),  # totals, no SNODAS vs memory only
    ("Additional inputs", "Precipitation climatology", None, "not used by the model"),                  # PRISM: permutation importance 0
    ("Additional inputs", "Wind shelter index", None, "errors not related to it"),                      # residual analysis, no model trained
    ("Loss and sampling", "Texture (gradient) loss term", pct(0.3469, 0.3394), ""),                    # chat export
    ("Loss and sampling", "Adversarial loss (GAN)", pct(0.4007, 0.3394), ""),                          # 05_results (v3: 0.4051)
    ("Loss and sampling", "Deep-snow sampling", pct(0.2532, 0.2421), ""),                              # r2 vs w1 (also 8 inputs dropped)
]
REF = [("What helped", "Temporal model vs released", pct(0.2418, 0.2652), ""),                          # c2 (held out) vs released single
       ("What helped", "Five-model ensemble vs one", pct(0.2504, 0.2678), "")]                          # released members
BAND = (pct(0.287, (0.287 + 0.314 + 0.298) / 3), pct(0.314, (0.287 + 0.314 + 0.298) / 3))
for g, l, v, n in ROWS + REF:
    print(f"{g:32s} {l:32s} {'' if v is None else f'{v:+.1f}%'} {n}")
print("seed band", [round(b, 1) for b in BAND])

FS, FSS = 16, 13.5
BLUE, GREEN, INK, GREY = "#2a6fb8", "#2e8b6e", "#1a1a1a", "#7a7a7a"
rows = ROWS + REF
# y positions with a gap between groups
ys, y, prev, heads = [], 0.0, None, []
for g, *_ in rows:
    if g != prev:
        y -= 0.95 if prev is not None else 0.0
        heads.append((g, y + 0.02)); y -= 0.9; prev = g
    ys.append(y); y -= 1.0
fig, ax = plt.subplots(figsize=(11.5, 8.6))
ax.axvspan(*BAND, color="#d0d0d0", alpha=0.55, lw=0, zorder=0)
ax.axvline(0, color=INK, lw=1.2, zorder=1)
for (g, lab, v, note), yy in zip(rows, ys):
    c = GREEN if g == "What helped" else BLUE
    ax.text(-0.02, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FSS + 0.5, color=INK)
    if v is None:
        ax.text(0.6, yy, note, ha="left", va="center", fontsize=FSS - 0.5, color=GREY, style="italic")
        continue
    ax.plot([0, v], [yy, yy], color=c, lw=1.6, alpha=0.5, zorder=2)
    ax.scatter([v], [yy], s=110, color=c, edgecolor="white", lw=1.4, zorder=3)
    ax.text(v + (0.6 if v >= 0 else -0.6), yy, ("0%" if abs(v) < 0.5 else f"{v:+.0f}%".replace("-", "−")), ha="left" if v >= 0 else "right", va="center", fontsize=FSS, color=INK)
for g, yy in heads:
    ax.text(-0.02, yy, g, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FSS + 1.5, color=INK, fontweight="bold")
ax.set_ylim(min(ys) - 0.8, 0.6); ax.set_xlim(-12, 23)
ax.set_yticks([]); ax.set_xlabel("Change in test error relative to baseline (%)", fontsize=FS)
ax.tick_params(axis="x", labelsize=FSS); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}".replace("-", "−") if v else "0"))
ax.grid(axis="x", alpha=0.22); ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
top = 0.35
ax.text(-11.6, top, "← better", ha="left", va="center", fontsize=FSS, color=GREY)
ax.text(22.6, top, "worse →", ha="right", va="center", fontsize=FSS, color=GREY)
ax.text((BAND[0] + BAND[1]) / 2, min(ys) - 0.62, "seed-to-seed variation", ha="center", va="center", fontsize=FSS - 1.5, color="#555555")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"null_results_dotplot.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + "null_results_dotplot.png")
