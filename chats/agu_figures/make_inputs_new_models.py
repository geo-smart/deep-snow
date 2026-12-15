"""All inputs of the new (temporal) models at one 14-day step of one test tile, in the style of chats/inputs.png
(the released model's inputs): one small map per input, grouped under a heading per data source.

34 inputs = the 37 dataset channels minus the three dropped from both final models (sdd_nmad, s1_snowoff_vv,
s1_snowoff_vh). The model with SNODAS (f3) does not use five of the weather inputs (mean temperature, degree days,
snowfall, solar radiation, PRISM annual precipitation); the model without SNODAS (n1) does not use the two SNODAS
inputs. Every input except the static ones is given to the model at all 22 steps; one step is shown.

Values are in physical units before standardizing. 1 km and 500 m inputs are drawn with bilinear interpolation,
as the model receives them. Colour limits: 2nd-98th percentile of each panel.

  python make_inputs_new_models.py [--cube Tuolumne_utm11n_tile53_wy2019] [--step 14]
"""
import argparse, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import zarr

sys.path.insert(0, "/mnt/working/brencher/repos/deep-snow/scripts/temporal")
import temporal_dataset as td

p = argparse.ArgumentParser()
p.add_argument("--cube", default="Tuolumne_utm11n_tile53_wy2019")
p.add_argument("--step", type=int, default=None, help="14-day step (0-21); default: the flight step with the most valid Sentinel-1 and Sentinel-2 pixels")
p.add_argument("--model", default="snodas", choices=["snodas", "nosnodas", "union"],
               help="snodas: the 29 inputs of the final model with SNODAS (f3); nosnodas: the 32 of the model without (n1); union: all 34")
a = p.parse_args()
OUT = "/mnt/working/brencher/repos/deep-snow/chats/agu_figures/"

g = zarr.open_consolidated(str(td.ROOT / "test" / f"{a.cube}.zarr"), mode="r")
full = (slice(0, td.TILE), slice(0, td.TILE))
fine = td.fine_physical(g, full)
coarse = td.raw_coarse_bins(g)
sdd = np.load(td.ROOT / "sdd" / (a.cube.split("_", 1)[1].rsplit("_wy", 1)[0] + ".npz"))["sdd_median"]

ok = fine["s1_valid"].mean((1, 2)) * fine["s2_valid"].mean((1, 2))
flights = sorted({int(s) for s in g["flight_step"][:] if 0 <= s < td.T})
for t in range(td.T):
    print(f"step {t:2d}  s1 valid {fine['s1_valid'][t].mean():.2f}  s2 valid {fine['s2_valid'][t].mean():.2f}  "
          f"modis snow cover {np.nanmean(coarse['modis_sc'][t]):5.1f}{'  flight' if t in flights else ''}")
t = a.step if a.step is not None else max(flights or range(td.T), key=lambda s: ok[s])
print("step shown:", t, " day of water year", int(t * td.BIN_DAYS + td.BIN_DAYS / 2))


def F(k):
    v = fine[k]
    return (v[t] if v.ndim == 3 else v).astype("float32")


def C(k):
    return coarse[k][t]


dowy = np.full((8, 8), t * td.BIN_DAYS + td.BIN_DAYS / 2, "float32")
# (heading, [(label, array, colormap, limits or None, coarse?)]); two headings may share a row
S1 = ("Sentinel-1 RTC data", [("vv", F("s1_vv"), "gray", None, 0), ("vh", F("s1_vh"), "gray", None, 0), ("valid", F("s1_valid"), "gray", (-0.6, 1.2), 0)])
S2 = ("Sentinel-2 Level-2A data",
      [(b, F(f"s2_{b}"), c, None, 0) for b, c in zip(td.S2_BANDS, ("Blues_r", "Greens_r", "Reds_r", "Greys_r", "Greys_r", "Greys_r"))]
      + [("ndsi", F("s2_ndsi"), "BuPu", None, 0), ("ndvi", F("s2_ndvi"), "YlGn", None, 0), ("valid", F("s2_valid"), "gray", (-0.6, 1.2), 0)])
DEM = ("Copernicus GLO-30 digital elevation model data",
       [(k, F(k), "viridis", None, 0) for k in ("elevation", "slope", "northness", "eastness", "curvature")] + [("topographic position", F("tpi"), "viridis", None, 0)])
MOD = ("MODIS snow cover", [("snow cover", C("modis_sc"), "Blues_r", (0, 100), 1), ("valid fraction", C("modis_valid_frac"), "gray", (0, 1), 1),
                            ("disappearance date", sdd, "viridis", None, 1)])
WX = ("gridMET and PRISM weather",
      [("mean temperature", C("tmean"), "RdBu_r", "sym", 1), ("degree days", C("pdd"), "Oranges", None, 1), ("cumulative degree days", C("cum_pdd"), "Oranges", None, 1),
       ("precipitation", C("pr"), "PuBu", None, 1), ("cumulative precipitation", C("cum_pr"), "PuBu", None, 1),
       ("snowfall", C("sf"), "PuBu", None, 1), ("cumulative snowfall", C("cum_sf"), "PuBu", None, 1),
       ("solar radiation", C("srad"), "YlOrBr", None, 1), ("annual precipitation", C("prism"), "PuBu", None, 1)])
SNO = ("SNODAS", [("snow depth", C("snodas_sd"), "Blues", None, 1), ("SWE", C("snodas_swe"), "Blues", None, 1)])
OTH = ("Other", [("forest cover", F("fcf"), "YlGn", None, 0), ("day of water year", dowy, "viridis", (0, 365), 0)])
# the validity masks (Sentinel-1, Sentinel-2) and the MODIS valid fraction are model inputs but are left out of the figure
S1, S2, MOD = ((h, [q for q in ps if not q[0].startswith("valid")]) for h, ps in (S1, S2, MOD))
if a.model == "snodas":     # f3 does not use mean temperature, degree days, snowfall, solar radiation, PRISM annual precipitation
    WX = ("gridMET weather", [q for q in WX[1] if q[0] in ("cumulative degree days", "precipitation", "cumulative precipitation", "cumulative snowfall")])
    ROWS = [[S2], [S1], [MOD], [WX, SNO], [DEM, OTH]]
elif a.model == "nosnodas":
    ROWS = [[S2], [S1], [MOD], [WX], [DEM, OTH]]
else:
    ROWS = [[S2], [S1], [MOD], [WX], [SNO], [DEM, OTH]]
print(sum(len(grp[1]) for row in ROWS for grp in row), "panels")

NC, CELL, GAP = max(sum(len(grp[1]) for grp in row) for row in ROWS), 2.05, 0.28          # columns, panel size (in), gap between panels (in)
HEAD, LAB, LEFT, TOPM = 0.62, 0.30, 0.15, 0.05   # heading height, panel-label height, margins (in)
W = LEFT * 2 + NC * CELL + (NC - 1) * GAP
ROWH = HEAD + LAB + CELL
H = TOPM + len(ROWS) * ROWH + 0.12
fig = plt.figure(figsize=(W, H))
for r, row in enumerate(ROWS):
    ytop = H - TOPM - r * ROWH
    col = 0
    for head, panels in row:
        x0 = LEFT + col * (CELL + GAP)
        fig.text(x0 / W, (ytop - HEAD * 0.72) / H, head, fontsize=25, ha="left", va="baseline")
        for label, arr, cmap, lim, is_coarse in panels:
            ax = fig.add_axes([(LEFT + col * (CELL + GAP)) / W, (ytop - ROWH) / H, CELL / W, CELL / H])
            arr = np.asarray(arr, "float32")
            v = arr[np.isfinite(arr)]
            if lim == "sym":
                m = float(np.percentile(np.abs(v), 98)) or 1.0; lim = (-m, m)
            elif lim is None:
                lim = tuple(np.percentile(v, (2, 98))) if v.size else (0, 1)
                if lim[0] == lim[1]:
                    lim = (lim[0] - 0.5, lim[1] + 0.5)
            cm = plt.get_cmap(cmap).copy(); cm.set_bad("0.82")
            ax.imshow(np.ma.masked_invalid(arr), cmap=cm, vmin=lim[0], vmax=lim[1], interpolation="bilinear" if is_coarse else "nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(label, fontsize=14.5 if len(label) < 19 else 12.5, pad=4)
            col += 1
name = "inputs_new_models" + {"snodas": "", "nosnodas": "_nosnodas", "union": "_all"}[a.model]
for ext in ("png", "pdf"):
    fig.savefig(OUT + f"{name}.{ext}", dpi=200 if ext == "png" else 150)
print("wrote", OUT + name + ".png")
