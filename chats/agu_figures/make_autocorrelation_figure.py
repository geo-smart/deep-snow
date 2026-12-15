"""Snow depth is autocorrelated in space and in time. Four panels:
  A  airborne lidar snow depth of one test tile-flight, with a station marked
  B  semivariogram of that map (distance)
  C  daily snow depth at the station (screened as in scripts/temporal/evaluate_snotel.py)
  D  semivariogram of the station record (time lag)

Semivariance: gamma(h) = 0.5 * mean((z(x + h) - z(x))^2), divided by the variance of the data so that both
panels read the same way (0 = identical, 1 = no more alike than two random values).
Space: every pair of valid lidar pixels separated by each of a set of pixel offsets (16 directions per lag
distance, log-spaced lags from 50 m to --max-km), pooled over direction. Variance: valid lidar pixels of the tile.
Time: every pair of valid days of the station's screened record separated by 1..--max-days days, over all water
years with data (2016-2023 are available), summer included. Variance: the same days.

  python make_autocorrelation_figure.py [--cube Kings_utm11n_tile119_wy2019 --flight ASO_50M_SD_USCAKC_20190326_clean --station WWC]
"""
import argparse, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import zarr
from pyproj import Transformer
sys.path.insert(0, "/mnt/working/brencher/repos/deep-snow/scripts/temporal")
import temporal_dataset as td
from evaluate_snotel import screen

p = argparse.ArgumentParser()
p.add_argument("--cube", default="Kings_utm11n_tile119_wy2019")
p.add_argument("--flight", default="ASO_50M_SD_USCAKC_20190326_clean")
p.add_argument("--station", default="WWC")
p.add_argument("--max-km", type=float, default=10.0)
p.add_argument("--max-days", type=int, default=120)
p.add_argument("--years", default="2019,2022", help="first,last water year shown in the time series (the semivariogram uses all years)")
p.add_argument("--basin", default="Kings River basin", help="label on the map, above the flight date")
p.add_argument("--station-label", default=None, help="label on the series panel (default: the station name)")
p.add_argument("--vmax", type=float, default=None)
a = p.parse_args()
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"
C_SPACE, C_TIME, INK, MUTED = "#1f5fa5", "#7b52ab", "#1a1a1a", "#6a6a6a"

# ---- lidar map and spatial semivariogram
g = zarr.open_consolidated(str(td.ROOT / "test" / f"{a.cube}.zarr"), mode="r")
f = [str(n) for n in g["flight_name"][:]].index(a.flight)
raw = g["aso_sd"][f]
z = np.where(raw == td.I16_NODATA, np.nan, raw * 0.01).astype("f8")
var_s = np.nanvar(z)
lags_px = np.unique(np.round(np.geomspace(1, a.max_km * 1000 / 50, 28)).astype(int))
h_s, g_s = [], []
for L in lags_px:
    num = cnt = 0.0; dist = []
    for th in np.arange(16) * np.pi / 16:          # half circle: (dy, dx) and (-dy, -dx) are the same pairs
        dy, dx = int(round(L * np.sin(th))), int(round(L * np.cos(th)))
        if dy == 0 and dx == 0:
            continue
        A = z[max(dy, 0):z.shape[0] + min(dy, 0), max(dx, 0):z.shape[1] + min(dx, 0)]
        B = z[max(-dy, 0):z.shape[0] + min(-dy, 0), max(-dx, 0):z.shape[1] + min(-dx, 0)]
        d2 = (A - B) ** 2; ok = np.isfinite(d2)
        num += d2[ok].sum(); cnt += ok.sum(); dist.append(np.hypot(dy, dx) * 50)
    h_s.append(np.mean(dist) / 1000); g_s.append(0.5 * num / cnt / var_s)
h_s, g_s = np.array(h_s), np.array(g_s)
print("space: variance %.3f m2; normalized semivariance at" % var_s, ", ".join(f"{h:.2f} km {v:.2f}" for h, v in zip(h_s[::3], g_s[::3])))

# ---- station record and temporal semivariogram
st = pd.read_csv(td.ROOT / "snotel" / "stations_test_tiles.csv", index_col=0)
d = pd.read_csv(td.ROOT / "snotel" / "snwd_test_tiles.csv", index_col=0, parse_dates=True)[a.station]
parts = []
for wy in range(d.index[0].year + 1, d.index[-1].year + 1):
    days = pd.date_range(f"{wy - 1}-10-01", f"{wy}-09-30")
    parts.append(pd.Series(screen(d.reindex(days).values.astype(float)), index=days))
s = pd.concat(parts)
v = s.values
var_t = np.nanvar(v)
h_t = np.arange(1, a.max_days + 1)
g_t = np.array([0.5 * np.nanmean((v[k:] - v[:-k]) ** 2) / var_t for k in h_t])
print("time: %d valid days, variance %.3f m2; normalized semivariance at" % (np.isfinite(v).sum(), var_t), ", ".join(f"{k} d {g_t[k - 1]:.2f}" for k in (1, 7, 14, 28, 56, 120) if k <= a.max_days))
at = g.attrs; b = at["bounds"]
sx, sy = Transformer.from_crs(4326, at["epsg"], always_xy=True).transform(st.loc[a.station, "lon"], st.loc[a.station, "lat"])
col, row = (sx - b[0]) / 50, (b[3] - sy) / 50
print("station", st.loc[a.station, "name"], "pixel", round(col), round(row))

# ---- figure: panels placed in inches so the map (with its colour bar) and the series below share edges
import datetime
FS, FSS = 19, 15.5
S = 4.1                                   # panel height = side of the square map (in)
L, CBW, CBGAP = 0.95, 0.20, 0.12          # left margin, colour bar width and gap
LW = S + CBGAP + CBW                      # width of the left column
RX, RW = L + LW + 1.80, 5.7               # right column: start and width
B0, VG = 0.85, 0.95                       # bottom margin, gap between rows
W, H = RX + RW + 0.2, B0 + 2 * S + VG + 0.15
fig = plt.figure(figsize=(W, H))
box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
axA, cax = box(L, B0 + S + VG, S, S), box(L + S + CBGAP, B0 + S + VG, CBW, S)
axB, axC, axD = box(RX, B0 + S + VG, RW, S), box(L, B0, LW, S), box(RX, B0, RW, S)

cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("#d9d9d9")
vmax = a.vmax or float(np.ceil(np.nanpercentile(z, 99.5)))
im = axA.imshow(np.ma.masked_invalid(z), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest", aspect="auto")
axA.plot(col, row, marker="^", ms=15, color="#E07B39", mec="white", mew=1.8, ls="none", zorder=5)
axA.set_xticks([]); axA.set_yticks([])
for sp in axA.spines.values():
    sp.set_color("#888888")
Hh, Ww = z.shape; bx0, by = 0.05 * Ww, 0.955 * Hh
axA.plot([bx0, bx0 + 200], [by, by], color=INK, lw=4, solid_capstyle="butt")
axA.text(bx0 + 100, by - 0.022 * Hh, "10 km", ha="center", va="bottom", fontsize=FSS, color=INK, bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1.5))
day = datetime.datetime.strptime(a.flight.split("_")[4], "%Y%m%d")
axA.text(0.035, 0.965, f"{a.basin}\n{day.strftime('%B')} {day.day}, {day.year}", transform=axA.transAxes, ha="left", va="top", fontsize=FSS + 1,
         color=INK, linespacing=1.3, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=4))
cb = fig.colorbar(im, cax=cax, extend="max"); cb.set_label("Lidar snow depth (m)", fontsize=FS, labelpad=8); cb.ax.tick_params(labelsize=FSS)
cb.outline.set_color("#888888")

axB.plot(h_s, g_s, color=C_SPACE, lw=3.2)
axB.set_xlabel("Distance (km)", fontsize=FS); axB.set_xlim(0, a.max_km)

y0, y1 = (int(q) for q in a.years.split(","))
show = s[f"{y0 - 1}-10-01":f"{y1}-09-30"]
axC.fill_between(show.index, 0, show.values, color="#E07B39", alpha=0.25, lw=0)
axC.plot(show.index, show.values, color="#E07B39", lw=2.2)
axC.set_ylabel("Snow depth (m)", fontsize=FS); axC.set_ylim(0, np.ceil(np.nanmax(show.values) * 1.12))
axC.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
axC.xaxis.set_major_locator(mdates.YearLocator()); axC.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axC.set_xlim(show.index[0], show.index[-1])
axC.plot([0.965], [0.925], marker="^", ms=13, color="#E07B39", mec="white", mew=1.5, ls="none", transform=axC.transAxes, clip_on=False)
axC.text(0.935, 0.925, a.station_label or st.loc[a.station, "name"], transform=axC.transAxes, ha="right", va="center", fontsize=FSS + 1, color=INK)

axD.plot(h_t, g_t, color=C_TIME, lw=3.2)
axD.set_xlabel("Time lag (days)", fontsize=FS); axD.set_xlim(0, a.max_days)
axD.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(30))

top = max(1.05, float(max(g_s.max(), g_t.max())) * 1.08)
for ax in (axB, axD):
    ax.set_ylim(0, top); ax.axhline(1, color=MUTED, lw=1.2, ls=":")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.25))
    ax.set_ylabel("Semivariance / variance", fontsize=FS)
for ax in (axB, axC, axD):
    ax.tick_params(labelsize=FSS, length=4, color="#888888"); ax.grid(alpha=0.22, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#888888")
name = f"autocorrelation_{a.flight.replace('ASO_50M_SD_', '').replace('_clean', '')}_{a.cube.split('_')[2]}_{a.station}"
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"{name}.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.08)
print("wrote", OUT + name + ".png")
