"""Acquisition dates of Sentinel-2 and Sentinel-1 over one temporal_v0 tile-year, from the same
catalogue the dataset builder used (Planetary Computer STAC; metadata only, no imagery), saved to
observation_dates_<cube>.json for make_observation_timeline.py.

  python fetch_observation_dates.py --split test --cube Tuolumne_utm11n_tile53_wy2022
"""
import argparse, json, sys
import numpy as np, pandas as pd, zarr
from pyproj import Transformer
sys.path.insert(0, "/mnt/working/brencher/repos/deep-snow/scripts/temporal")
from build_tile_year import search

p = argparse.ArgumentParser()
p.add_argument("--split", default="test"); p.add_argument("--cube", default="Tuolumne_utm11n_tile53_wy2022")
a = p.parse_args()
g = zarr.open(f"/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/{a.split}/{a.cube}.zarr", mode="r")
at = dict(g.attrs); wy = at["water_year"]
t0 = pd.Timestamp(f"{wy - 1}-10-01"); t1 = t0 + pd.Timedelta(days=307)
tr = Transformer.from_crs(at["epsg"], 4326, always_xy=True)
xs, ys = tr.transform([at["bounds"][0], at["bounds"][2], at["bounds"][0], at["bounds"][2]], [at["bounds"][1], at["bounds"][1], at["bounds"][3], at["bounds"][3]])
bbox = [min(xs), min(ys), max(xs), max(ys)]
rng = f"{t0:%Y-%m-%d}/{t1:%Y-%m-%d}"
s2 = search(["sentinel-2-l2a"], bbox, rng)
s1 = search(["sentinel-1-rtc"], bbox, rng)
# Sentinel-2: one entry per solar day (local date), lowest scene cloud cover of that day's items
lon = (bbox[0] + bbox[2]) / 2
d2 = {}
for i in s2:
    day = (pd.Timestamp(i.properties["datetime"]).tz_localize(None) + pd.Timedelta(hours=lon / 15)).strftime("%Y-%m-%d")
    d2[day] = min(d2.get(day, 101), i.properties.get("eo:cloud_cover", 101))
d1 = {}
for i in s1:
    day = pd.Timestamp(i.properties["datetime"]).tz_localize(None).strftime("%Y-%m-%d")
    d1.setdefault(i.properties["sat:relative_orbit"], set()).add(day)
import xarray as xr
xd = xr.open_zarr(f"/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/{a.split}/{a.cube}.zarr")
dts = lambda name: [None if pd.isna(t) else pd.Timestamp(t).strftime("%Y-%m-%d") for t in xd[name].values]
out = dict(cube=a.cube, water_year=wy, start=f"{t0:%Y-%m-%d}", end=f"{t1:%Y-%m-%d}",
           s2_days=sorted(d2), s2_scene_cloud=[d2[k] for k in sorted(d2)],
           s1_passes={str(k): sorted(v) for k, v in d1.items()},
           kept_s2=dts("s2_date"), kept_s1=dts("s1_date"),
           kept_s2_clear=[float(x) for x in g["s2_clear_fraction"][:]],
           flights=[str(n) for n in g["flight_name"][:]], flight_step=[int(x) for x in g["flight_step"][:]])
json.dump(out, open(f"/mnt/working/brencher/repos/deep-snow/chats/agu_figures/observation_dates_{a.cube}.json", "w"), indent=1)
print("S2 items", len(s2), "solar days", len(d2), "| S1 items", len(s1), {k: len(v) for k, v in d1.items()})
print("kept s2", out["kept_s2"][:4], "kept s1", out["kept_s1"][:4])
