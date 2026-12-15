"""Station time series on test tiles: the CNN with natural spatial context only (no engineered context) without
and with memory (natural temporal context). Reads the per-step station table each run saved
(runs/<run>/snotel_steps.csv, from scripts/temporal/evaluate_snotel.py)."""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
sys.path[:0] = ["/mnt/working/brencher/repos/deep-snow/scripts/temporal", "/mnt/working/brencher/repos/deep-snow"]
import evaluate_snotel as es

R = "/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/runs/"
NO_MEM, MEM = "m_snat_tnone", "m_snat_tnat"
CUBES = ["Kings_utm11n_tile119_wy2019", "WindyGap_utm13n_tile87_wy2022", "Kings_utm11n_tile119_wy2023"]
C_NO, C_MEM, INK = "#d9722c", "#2a6fb8", "#1a1a1a"

a = pd.read_csv(R + NO_MEM + "/snotel_steps.csv", parse_dates=["date"]); b = pd.read_csv(R + MEM + "/snotel_steps.csv", parse_dates=["date"])
stations, snwd = es.load_stations(); snwd = snwd.where((snwd >= 0) & (snwd <= 15))
panels = []
for c in CUBES:
    for sid in a[a.cube == c].station.unique():
        wy = int(c[-4:]); days = pd.date_range(f"{wy - 1}-10-01", f"{wy}-08-04", freq="D")
        obs = es.screen(snwd[sid].reindex(days).values.astype(float).copy())
        if np.isfinite(obs).any():
            panels.append((c, sid, days, obs))
ncol = 3; nrow = int(np.ceil(len(panels) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(13.5, 3.1 * nrow), squeeze=False)
for ax, (c, sid, days, obs) in zip(axes.ravel(), panels):
    ga, gb = a[(a.cube == c) & (a.station == sid)], b[(b.cube == c) & (b.station == sid)]
    h_obs, = ax.plot(days, obs, color=INK, lw=1.8, zorder=3)
    h_no, = ax.plot(ga.date, ga.temporal, color=C_NO, lw=2, marker="o", ms=4, zorder=4)
    h_mem, = ax.plot(gb.date, gb.temporal, color=C_MEM, lw=2, marker="o", ms=4, zorder=5)
    lid = ga.dropna(subset=["lidar"])
    h_lid, = ax.plot(lid.date, lid.lidar, ls="none", marker="D", ms=8, mfc="white", mec=INK, mew=1.6, zorder=6)
    for g_, col in ((ga, C_NO), (gb, C_MEM)):
        v = g_.dropna(subset=["snotel"]); r2 = es.r2_rmse_bias(v.temporal, v.snotel)[0]
        print(f"{c[:22]:22s} {sid:12s} {stations.loc[sid, 'name'][:24]:24s} {'no memory' if col == C_NO else 'memory   '} R2 {r2:+.2f}")
    ax.set_title(f"{stations.loc[sid, 'name']}, {c[-4:]}", fontsize=13, loc="left")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(10, 12, 2, 4, 6, 8))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_ylim(0, None); ax.tick_params(labelsize=11); ax.grid(axis="y", alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
for ax in axes.ravel()[len(panels):]:
    ax.axis("off")
for r in range(nrow):
    axes[r, 0].set_ylabel("Snow depth (m)", fontsize=13)
fig.legend([h_obs, h_lid, h_no, h_mem], ["Station", "Lidar", "No memory", "Memory"], loc="upper center", ncol=4, frameon=False, fontsize=14,
           bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.955))
for ext in ("png", "pdf"):
    fig.savefig(f"/mnt/working/brencher/repos/deep-snow/chats/agu_figures/memory_snotel_timeseries_natural.{ext}", dpi=200)
