"""Observation timeline for one tile and water year: what the current dataset keeps (one image per
fixed 14-day step) against everything that was observed, plus planned sensors.

Real dates (observation_dates_<cube>.json from fetch_observation_dates.py): Sentinel-2 acquisition
days (all of them, not screened for cloud), Sentinel-1 passes of the orbit the builder chose, the
images kept in the cube, and the lidar flights (flights covering under 1% of the tile are left out).
Schematic rows, drawn open and lighter: NISAR at its 12-day repeat and ICESat-2 at its 91-day
repeat, both with arbitrary phase (neither has data for this water year / was queried).

  python make_observation_timeline.py --cube Tuolumne_utm11n_tile53_wy2022
"""
import argparse, json
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

p = argparse.ArgumentParser()
p.add_argument("--cube", default="Tuolumne_utm11n_tile53_wy2022")
p.add_argument("--orbit", default="144")
p.add_argument("--skip-flights", default="Carson", help="flights whose name contains this are left out")
a = p.parse_args()
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
d = json.load(open(OUT + f"observation_dates_{a.cube}.json"))
T = lambda xs: [pd.Timestamp(x) for x in xs if x]
t0, t1 = pd.Timestamp(d["start"]), pd.Timestamp(d["end"])
flights = T([n.split("_")[4] for n in d["flights"] if a.skip_flights not in n])
s2_all, s1_all = T(d["s2_days"]), T(d["s1_passes"][a.orbit])
s2_kept, s1_kept = T(d["kept_s2"]), T(d["kept_s1"])
nisar = list(pd.date_range(t0 + pd.Timedelta(days=4), t1, freq="12D"))
icesat = list(pd.date_range(t0 + pd.Timedelta(days=37), t1, freq="91D"))
print(len(s2_all), "S2 days;", len(s1_all), "S1 passes;", len(s2_kept), len(s1_kept), "kept;", len(flights), "flights")

S2, S1, LID, NEW, INK, GREY = "#0072B2", "#CC79A7", "#1a1a1a", "#7a7a7a", "#1a1a1a", "#6a6a6a"
FS, FSS = 16, 13.5
# rows: (y, label, dates, colour, filled)
top = [(9.0, f"Sentinel-2 ({len(s2_kept)})", s2_kept, S2, True), (8.0, f"Sentinel-1 ({len(s1_kept)})", s1_kept, S1, True),
       (7.0, f"Lidar flights ({len(flights)})", flights, LID, True)]
bot = [(4.6, f"Sentinel-2 ({len(s2_all)})", s2_all, S2, True), (3.6, f"Sentinel-1 ({len(s1_all)})", s1_all, S1, True),
       (2.6, f"Lidar flights ({len(flights)})", flights, LID, True),
       (1.6, "NISAR (planned)", nisar, NEW, False), (0.6, "ICESat-2 (planned)", icesat, NEW, False)]
fig, ax = plt.subplots(figsize=(12.5, 6.6))
# fixed 14-day steps behind the top block
for k in range(22):
    s = t0 + pd.Timedelta(days=14 * k)
    ax.fill_between([s, s + pd.Timedelta(days=14)], 6.45, 9.55, color="#e9e9e9" if k % 2 == 0 else "#f6f6f6", lw=0, zorder=0)
for y, lab, dates, c, filled in top + bot:
    lid = lab.startswith("Lidar")
    ax.scatter(dates, [y] * len(dates), s=150 if lid else 62, marker="v" if lid else "o", facecolor=c if filled else "white",
               edgecolor=c, lw=0 if filled else 1.8, zorder=3, clip_on=False)
    ax.text(-0.015, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FSS + 0.5, color=INK if filled else GREY)
for y, head in ((10.25, "Current dataset: one image per fixed 14-day step"), (5.45, "Temporal-native dataset: one step per observation")):
    ax.text(0.0, y, head, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=FS, color=INK, fontweight="bold")
ax.set_xlim(t0 - pd.Timedelta(days=2), t1 + pd.Timedelta(days=2)); ax.set_ylim(0.0, 10.8)
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.tick_params(axis="x", labelsize=FSS); ax.set_yticks([])
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
name = f"observation_timeline_{a.cube}"
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"{name}.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT + name + ".png")
