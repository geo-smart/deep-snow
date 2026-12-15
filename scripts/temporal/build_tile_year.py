"""
Build one spatio-temporal training cube for a (32 km tile, water year).

Output: one Zarr store with
  fine  (50 m, 640x640):  per-14-day-bin Sentinel-1 (vv, vh), Sentinel-2 (6 bands + SCL), static
                          terrain / forest cover / snow-off S1, and every ASO flight in the water year
  coarse (1 km, 32x32):   daily SNODAS (depth, SWE), gridMET (tmmn, tmmx, pr, srad), MODIS NDSI snow cover

Time axis: 22 bins of 14 days starting Oct 1 (-> Aug 5). Coarse data are daily over the same span.
All arrays are stored as scaled integers with zstd compression; see ENCODING for scale factors.

Docs: docs/decisions/temporal-dataset.md, docs/implementation/temporal-dataset.md
"""
import argparse
import gzip
import json
import shutil
import tarfile
import tempfile
import time
import traceback
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rioxarray as rxr  # noqa: F401
import xarray as xr
from numcodecs import Blosc
from odc.geo.geobox import GeoBox
from rasterio.enums import Resampling

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
STORAGE = Path("/mnt/storage/brencher/repos/deep-snow/data")
ASO_ZIP = STORAGE / "ASO_50m_SD_cleaned.zip"
GRIDMET_DIR = STORAGE / "gridmet"
SNODAS_CACHE = REPO_ROOT / "data" / "cache" / "snodas"
FCF_PATH = REPO_ROOT / "data" / "cache" / "fcf"

N_BINS = 22
BIN_DAYS = 14
FINE_RES = 50
COARSE_RES = 1000
S2_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
S2_CLEAR_SCL = [4, 5, 6, 11]  # vegetation, not-vegetated, water, snow/ice
GRIDMET_VARS = {  # file prefix -> variable name inside the file
    "tmmn": "air_temperature",
    "tmmx": "air_temperature",
    "pr": "precipitation_amount",
    "srad": "surface_downwelling_shortwave_flux_in_air",
}
I16_NODATA = -32768
BUILDER_VERSION = 1
TIMINGS = {}
NOTES = {}


class timed:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.time()
        print(f"[{pd.Timestamp.now():%H:%M:%S}] >>> {self.name}", flush=True)

    def __exit__(self, *exc):
        TIMINGS[self.name] = round(time.time() - self.t0, 1)
        print(f"[{pd.Timestamp.now():%H:%M:%S}] <<< {self.name}: {TIMINGS[self.name]} s", flush=True)


def retry(fn, tries=4, wait=20, label=""):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:  # network sources fail transiently
            print(f"    {label} attempt {attempt + 1}/{tries} failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            if attempt == tries - 1:
                raise
            time.sleep(wait * (attempt + 1))


def make_stac():
    import planetary_computer
    import pystac_client

    return pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace
    )


def search(collections, bbox_ll, datetime, **kw):
    def _go():
        return list(make_stac().search(collections=collections, bbox=bbox_ll, datetime=datetime, **kw).item_collection())

    return retry(_go, label=f"search {collections}")


def to_i16(arr, scale, lo=-32767, hi=32767):
    out = np.round(np.asarray(arr, dtype="float64") * scale)
    out = np.where(np.isfinite(out), np.clip(out, lo, hi), I16_NODATA)
    return out.astype("int16")


# --------------------------------------------------------------------------------------- grids
def make_grids(bounds, epsg):
    xmin, ymin, xmax, ymax = bounds
    fine = GeoBox.from_bbox((xmin, ymin, xmax, ymax), crs=f"EPSG:{epsg}", resolution=FINE_RES, tight=True)
    coarse = GeoBox.from_bbox((xmin, ymin, xmax, ymax), crs=f"EPSG:{epsg}", resolution=COARSE_RES, tight=True)
    return fine, coarse


def template(gbox):
    """Empty georeferenced DataArray on a GeoBox, for rio.reproject_match."""
    c = gbox.coordinates
    da = xr.DataArray(
        np.zeros(gbox.shape, dtype="float32"),
        dims=("y", "x"),
        coords={"y": c["y"].values, "x": c["x"].values},
    )
    return da.rio.write_crs(gbox.crs.to_wkt())


# --------------------------------------------------------------------------------------- ASO
def load_aso(fine, bounds, epsg, wy, dates):
    import zipfile

    zone = f"utm{str(epsg)[-2:]}n"
    names = [n for n in zipfile.ZipFile(ASO_ZIP).namelist() if f"/{zone}/" in n and n.endswith(".tif")]
    tmpl = template(fine)
    flights = []
    for name in sorted(names):
        stem = Path(name).stem
        date = pd.to_datetime(stem.split("_")[-2])
        if not (dates[0] <= date <= dates[-1]):
            continue
        with rasterio.open(f"/vsizip/{ASO_ZIP}/{name}") as src:
            b = src.bounds
        if b.right <= bounds[0] or b.left >= bounds[2] or b.top <= bounds[1] or b.bottom >= bounds[3]:
            continue
        da = rxr.open_rasterio(f"/vsizip/{ASO_ZIP}/{name}", masked=True).squeeze(drop=True)
        da = da.where(da >= 0)
        da = da.rio.reproject_match(tmpl, resampling=Resampling.bilinear).values
        n_valid = int(np.isfinite(da).sum())
        if n_valid == 0:
            continue
        flights.append((stem, date, da))
        print(f"    {stem}: {n_valid} valid px ({n_valid / da.size:.1%})", flush=True)
    return flights


# --------------------------------------------------------------------------------------- Sentinel-1
def load_s1(fine, bbox_ll, dates, bin_centers):
    import odc.stac

    snowoff_center = pd.Timestamp(f"{dates[0].year}-09-10")
    t0 = snowoff_center - pd.Timedelta(days=14)
    items = search(["sentinel-1-rtc"], bbox_ll, f"{t0:%Y-%m-%d}/{dates[-1]:%Y-%m-%d}")
    # descending (local morning) passes only, matching dataset_prep / the inference pipeline
    items = [i for i in items if pd.Timestamp(i.properties["datetime"]).hour > 11]
    NOTES["s1_items_descending"] = len(items)
    orbit_of = {}
    for i in items:
        orbit_of[i.properties["sat:absolute_orbit"]] = i.properties["sat:relative_orbit"]

    def _load():
        ds = odc.stac.load(
            items, bands=["vv", "vh"], geobox=fine, groupby="sat:absolute_orbit",
            chunks={"x": 640, "y": 640}, resampling="bilinear", fail_on_error=False,
        )
        return ds.compute(scheduler="threads", num_workers=8)

    ds = retry(_load, label="S1 load")
    ds = ds.where((ds.vv > 0) & (ds.vh > 0))
    # map each loaded time slice back to its relative orbit
    abs_orbits = sorted(orbit_of)
    item_times = {}
    for i in items:
        item_times.setdefault(i.properties["sat:absolute_orbit"], []).append(pd.Timestamp(i.properties["datetime"]).tz_localize(None))
    slice_times = pd.DatetimeIndex(ds.time.values)
    rel = []
    for t in slice_times:
        best = min(abs_orbits, key=lambda a: min(abs((t - x).total_seconds()) for x in item_times[a]))
        rel.append(orbit_of[best])
    rel = np.array(rel)
    cover = np.isfinite(ds.vv.values).mean(axis=(1, 2))
    stats = {int(r): {"n": int((rel == r).sum()), "mean_cover": float(cover[rel == r].mean())} for r in np.unique(rel)}
    NOTES["s1_orbits"] = stats
    # choose the relative orbit that best covers the tile; ties -> more acquisitions
    chosen = max(stats, key=lambda r: (round(stats[r]["mean_cover"], 2), stats[r]["n"]))
    NOTES["s1_chosen_relative_orbit"] = chosen
    print(f"    S1 orbits {stats} -> using {chosen}", flush=True)
    keep = rel == chosen
    ds, slice_times, cover = ds.isel(time=keep), slice_times[keep], cover[keep]

    def pick(center, half_window):
        dt = np.abs((slice_times - center).days)
        ok = (dt <= half_window) & (cover > 0.01)
        if not ok.any():
            return None
        # prefer best coverage, then nearest in time
        score = np.where(ok, np.round(cover, 1) * 1000 - dt, -np.inf)
        return int(np.argmax(score))

    shape = (len(bin_centers),) + fine.shape
    vv = np.full(shape, np.nan, "float32")
    vh = np.full(shape, np.nan, "float32")
    doy = np.full(len(bin_centers), np.datetime64("NaT"), "datetime64[ns]")
    for k, c in enumerate(bin_centers):
        j = pick(c, BIN_DAYS // 2)
        if j is not None:
            vv[k], vh[k], doy[k] = ds.vv.values[j], ds.vh.values[j], slice_times[j].to_datetime64()
    j = pick(snowoff_center, 14)
    off = (ds.vv.values[j], ds.vh.values[j], slice_times[j]) if j is not None else (None, None, None)
    NOTES["s1_bins_filled"] = int(np.isfinite(doy.astype("float64")).sum() if False else (~np.isnat(doy)).sum())
    NOTES["s1_snowoff_date"] = str(off[2])
    db = lambda a: 10 * np.log10(a)  # noqa: E731
    return db(vv), db(vh), doy, (None if off[0] is None else db(off[0])), (None if off[1] is None else db(off[1]))


# --------------------------------------------------------------------------------------- Sentinel-2
def load_s2(fine, bbox_ll, dates, bin_starts):
    import odc.stac

    items = search(["sentinel-2-l2a"], bbox_ll, f"{dates[0]:%Y-%m-%d}/{dates[-1]:%Y-%m-%d}")
    NOTES["s2_items"] = len(items)

    def _scl():
        ds = odc.stac.load(items, bands=["SCL"], geobox=fine, groupby="solar_day",
                           chunks={"x": 640, "y": 640}, resampling="nearest", fail_on_error=False)
        return ds.compute(scheduler="threads", num_workers=8)

    with timed("s2_scl_screen"):
        scl = retry(_scl, label="S2 SCL load")
    times = pd.DatetimeIndex(scl.time.values)
    clear = np.isin(scl.SCL.values, S2_CLEAR_SCL).mean(axis=(1, 2))
    NOTES["s2_solar_days"] = len(times)

    # pick the clearest day per bin; ties (within 5%) -> closest to the bin centre
    chosen = {}
    for k, start in enumerate(bin_starts):
        in_bin = np.where((times.normalize() >= start) & (times.normalize() < start + pd.Timedelta(days=BIN_DAYS)))[0]
        if len(in_bin) == 0 or clear[in_bin].max() < 0.02:
            continue
        center = start + pd.Timedelta(days=BIN_DAYS // 2)
        best = max(in_bin, key=lambda j: (round(clear[j] / 0.05), -abs((times[j] - center).days)))
        chosen[k] = int(best)

    day_of = lambda i: (pd.Timestamp(i.properties["datetime"]).tz_localize(None)).normalize()  # noqa: E731
    chosen_days = {times[j].normalize() for j in chosen.values()}
    # solar_day grouping can shift the UTC date by one; keep items within a day of a chosen slice
    sel_items = [i for i in items if any(abs((day_of(i) - d).days) <= 1 for d in chosen_days)]

    def _bands():
        ds = odc.stac.load(sel_items, bands=S2_BANDS, geobox=fine, groupby="solar_day",
                           chunks={"x": 640, "y": 640}, resampling="bilinear", fail_on_error=False)
        return ds.compute(scheduler="threads", num_workers=8)

    with timed("s2_band_load"):
        bands = retry(_bands, label="S2 band load")
    btimes = pd.DatetimeIndex(bands.time.values)

    nb = len(bin_starts)
    out = np.zeros((nb, len(S2_BANDS)) + fine.shape, "uint16")
    scl_out = np.zeros((nb,) + fine.shape, "uint8")
    s2_date = np.full(nb, np.datetime64("NaT"), "datetime64[ns]")
    baseline = np.full(nb, np.nan, "float32")
    clear_frac = np.zeros(nb, "float32")
    for k, j in chosen.items():
        jb = int(np.argmin(np.abs((btimes - times[j]).total_seconds())))
        if abs((btimes[jb] - times[j]).total_seconds()) > 3600:
            continue
        for b, name in enumerate(S2_BANDS):
            out[k, b] = bands[name].values[jb]
        scl_out[k] = scl.SCL.values[j]
        s2_date[k] = times[j].to_datetime64()
        clear_frac[k] = clear[j]
        same_day = [i for i in items if abs((pd.Timestamp(i.properties["datetime"]).tz_localize(None) - times[j]).total_seconds()) < 3600]
        if same_day:
            baseline[k] = float(same_day[0].properties.get("s2:processing_baseline", "nan"))
    NOTES["s2_bins_filled"] = int((~np.isnat(s2_date)).sum())
    NOTES["s2_clear_fraction_per_bin"] = [round(float(c), 2) for c in clear_frac]
    return out, scl_out, s2_date, baseline, clear_frac


# --------------------------------------------------------------------------------------- SNODAS
def ensure_snodas_tar(date):
    """Return the cached SNODAS archive for a date, downloading it if needed. None if NSIDC has no file."""
    import os
    import urllib.error

    SNODAS_CACHE.mkdir(parents=True, exist_ok=True)
    tar_path = SNODAS_CACHE / f"SNODAS_{date:%Y%m%d}.tar"
    missing = SNODAS_CACHE / f"SNODAS_{date:%Y%m%d}.missing"
    if tar_path.exists() and tar_path.stat().st_size > 0:
        return tar_path
    if missing.exists():
        return None
    url = (f"https://noaadata.apps.nsidc.org/NOAA/G02158/masked/{date.year}/"
           f"{date:%m}_{date:%b}/SNODAS_{date:%Y%m%d}.tar")
    tmp_dl = SNODAS_CACHE / f"SNODAS_{date:%Y%m%d}.{os.getpid()}.part"
    try:
        retry(lambda: urllib.request.urlretrieve(url, tmp_dl), tries=3, wait=5, label=f"snodas {date:%Y%m%d}")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            missing.touch()
            return None
        raise
    os.replace(tmp_dl, tar_path)
    NOTES["snodas_downloaded"] = NOTES.get("snodas_downloaded", 0) + 1
    return tar_path


def snodas_day(date, tmpl):
    tar_path = ensure_snodas_tar(date)
    if tar_path is None:
        raise FileNotFoundError("no SNODAS archive on NSIDC")
    out = {}
    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(tar_path) as tar:
            members = [m for m in tar.getmembers() if ("ssmv11036" in m.name or "ssmv11034" in m.name)]
            tar.extractall(td, members=members, filter="data")
        for gz in Path(td).glob("*.gz"):
            with gzip.open(gz, "rb") as s, open(gz.with_suffix(""), "wb") as d:
                shutil.copyfileobj(s, d)
        for code, name in (("11036", "sd"), ("11034", "swe")):
            txt = list(Path(td).glob(f"us_ssmv{code}*.txt"))
            if not txt:
                continue
            da = rxr.open_rasterio(txt[0]).squeeze(drop=True)
            if da.rio.crs is None:
                da = da.rio.write_crs("EPSG:4326")
            b = tmpl.rio.transform_bounds("EPSG:4326")
            da = da.rio.clip_box(b[0] - 0.1, b[1] - 0.1, b[2] + 0.1, b[3] + 0.1).astype("float32")
            da = da.where(da != -9999)
            out[name] = da.rio.reproject_match(tmpl, resampling=Resampling.bilinear).values  # mm
    return out


def load_snodas(coarse, dates):
    tmpl = template(coarse)
    sd = np.full((len(dates),) + coarse.shape, np.nan, "float32")
    swe = sd.copy()
    missing = []
    for d, date in enumerate(dates):
        try:
            day = snodas_day(date, tmpl)
            sd[d], swe[d] = day["sd"], day["swe"]
        except Exception as exc:
            missing.append(f"{date:%Y%m%d}: {type(exc).__name__}")
        if d % 50 == 0:
            print(f"    snodas day {d}/{len(dates)}", flush=True)
    NOTES["snodas_missing_days"] = missing
    return sd, swe


# --------------------------------------------------------------------------------------- gridMET
def ensure_gridmet_file(prefix, year):
    import os

    GRIDMET_DIR.mkdir(parents=True, exist_ok=True)
    fp = GRIDMET_DIR / f"{prefix}_{year}.nc"
    if not fp.exists():
        url = f"https://www.northwestknowledge.net/metdata/data/{prefix}_{year}.nc"
        part = GRIDMET_DIR / f"{prefix}_{year}.{os.getpid()}.part"
        retry(lambda: urllib.request.urlretrieve(url, part), tries=3, wait=10, label=f"gridmet {fp.name}")
        os.replace(part, fp)
    return fp


def load_gridmet(coarse, dates):
    GRIDMET_DIR.mkdir(parents=True, exist_ok=True)
    tmpl = template(coarse)
    b = tmpl.rio.transform_bounds("EPSG:4326")
    out = {}
    for prefix, var in GRIDMET_VARS.items():
        parts = []
        for year in sorted({dates[0].year, dates[-1].year}):
            fp = ensure_gridmet_file(prefix, year)
            ds = xr.open_dataset(fp)
            da = ds[var].sel(lon=slice(b[0] - 0.2, b[2] + 0.2), lat=slice(b[3] + 0.2, b[1] - 0.2)).load()
            parts.append(da)
            ds.close()
        da = xr.concat(parts, dim="day").sel(day=slice(dates[0], dates[-1]))
        da = da.rename({"lon": "x", "lat": "y"}).rio.write_crs("EPSG:4326")
        arr = np.full((len(dates),) + coarse.shape, np.nan, "float32")
        days = pd.DatetimeIndex(da.day.values)
        rp = da.rio.reproject_match(tmpl, resampling=Resampling.bilinear).values
        idx = dates.get_indexer(days)
        arr[idx[idx >= 0]] = rp[idx >= 0]
        out[prefix] = arr
        NOTES[f"gridmet_{prefix}_days"] = int((idx >= 0).sum())
    return out


# --------------------------------------------------------------------------------------- MODIS
def load_modis(fine, coarse, bbox_ll, dates):
    """Daily Terra MOD10A1 NDSI snow cover, loaded at 500 m and block-averaged 2x2 to 1 km (valid obs only)."""
    import odc.stac

    items = search(["modis-10A1-061"], bbox_ll, f"{dates[0]:%Y-%m-%d}/{dates[-1]:%Y-%m-%d}")
    items = [i for i in items if i.id.startswith("MOD10A1")]
    NOTES["modis_items"] = len(items)
    b = fine.boundingbox
    gb500 = GeoBox.from_bbox((b.left, b.bottom, b.right, b.top), crs=fine.crs, resolution=500, tight=True)

    def _load():
        ds = odc.stac.load(items, bands=["NDSI_Snow_Cover"], geobox=gb500, groupby="solar_day",
                           chunks={"x": 64, "y": 64}, resampling="nearest", fail_on_error=False)
        return ds.compute(scheduler="threads", num_workers=8)

    ds = retry(_load, label="MODIS load")
    raw = ds.NDSI_Snow_Cover.values.astype("float32")  # 0-100 valid; >100 are flags (cloud, night, water, ...)
    valid = raw <= 100
    val = np.where(valid, raw, 0)
    f = COARSE_RES // 500  # 2x2 blocks
    n, h, w = raw.shape
    vsum = val.reshape(n, h // f, f, w // f, f).sum(axis=(2, 4))
    vcnt = valid.reshape(n, h // f, f, w // f, f).sum(axis=(2, 4))
    mean = np.where(vcnt > 0, vsum / np.maximum(vcnt, 1), np.nan)
    out = np.full((len(dates),) + coarse.shape, 255, "uint8")
    cnt = np.zeros((len(dates),) + coarse.shape, "uint8")
    days = pd.DatetimeIndex(ds.time.values).normalize()
    idx = dates.get_indexer(days)
    good = idx >= 0
    out[idx[good]] = np.where(np.isfinite(mean), np.round(mean), 255).astype("uint8")[good]
    cnt[idx[good]] = vcnt.astype("uint8")[good]
    NOTES["modis_days"] = int(good.sum())
    NOTES["modis_valid_fraction"] = round(float((out != 255).mean()), 3)
    return out, cnt


# --------------------------------------------------------------------------------------- static
def load_static(fine, bbox_ll):
    import planetary_computer
    import xdem
    from rioxarray.merge import merge_arrays

    tmpl = template(fine)
    items = search(["cop-dem-glo-30"], bbox_ll, None)
    tiles = [rxr.open_rasterio(planetary_computer.sign(i.assets["data"]).href).squeeze(drop=True) for i in items]
    dem = merge_arrays(tiles) if len(tiles) > 1 else tiles[0]
    pad = 0.02
    dem = dem.rio.clip_box(bbox_ll[0] - pad, bbox_ll[1] - pad, bbox_ll[2] + pad, bbox_ll[3] + pad)
    elev = dem.rio.reproject_match(tmpl, resampling=Resampling.bilinear).values.astype("float32")
    # terrain derivatives with xdem, as in notebooks/dataset_prep/subset.ipynb
    x0, y0 = float(tmpl.x[0]), float(tmpl.y[0])
    transform = rasterio.transform.from_origin(x0 - FINE_RES / 2, y0 + FINE_RES / 2, FINE_RES, FINE_RES)
    d = xdem.DEM.from_array(elev, transform, crs=fine.crs.to_wkt())
    out = {"elevation": elev}
    for name in ("slope", "aspect", "curvature", "topographic_position_index"):
        out[{"topographic_position_index": "tpi"}.get(name, name)] = np.asarray(
            getattr(xdem.terrain, name)(d).data.filled(np.nan), dtype="float32"
        )
    # forest cover fraction (cached global raster used by the inference pipeline)
    from deep_snow.acquisition import ensure_fcf_file

    fcf = rxr.open_rasterio(ensure_fcf_file(None)).squeeze(drop=True)
    fcf = fcf.rio.clip_box(bbox_ll[0] - pad, bbox_ll[1] - pad, bbox_ll[2] + pad, bbox_ll[3] + pad).astype("float32")
    fcf = fcf.where(fcf <= 100) / 100
    out["fcf"] = fcf.rio.reproject_match(tmpl, resampling=Resampling.bilinear).values.astype("float32")
    return out


# --------------------------------------------------------------------------------------- main
def build(tile_id, split, bounds, epsg, wy, out_root, site):
    t_start = time.time()
    fine, coarse = make_grids(bounds, epsg)
    assert fine.shape == (640, 640) and coarse.shape == (32, 32), (fine.shape, coarse.shape)
    tmpl = template(fine)
    bbox_ll = list(tmpl.rio.transform_bounds("EPSG:4326"))
    start = pd.Timestamp(f"{wy - 1}-10-01")
    dates = pd.date_range(start, periods=N_BINS * BIN_DAYS, freq="D")
    bin_starts = pd.date_range(start, periods=N_BINS, freq=f"{BIN_DAYS}D")
    bin_centers = bin_starts + pd.Timedelta(days=BIN_DAYS // 2)
    out_path = Path(out_root) / split / f"{site}_utm{str(epsg)[-2:]}n_tile{tile_id}_wy{wy}.zarr"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"building {out_path}\n  bounds={bounds} epsg={epsg} dates={dates[0].date()}..{dates[-1].date()}", flush=True)

    errors = {}
    results = {}

    def stage(name, fn):
        try:
            with timed(name):
                results[name] = fn()
        except Exception:
            errors[name] = traceback.format_exc()
            print(f"!!! stage {name} FAILED\n{errors[name]}", flush=True)
            results[name] = None

    stage("aso", lambda: load_aso(fine, bounds, epsg, wy, dates))
    summary_path = str(out_path).replace(".zarr", "_summary.json")
    if "aso" not in errors and not results["aso"]:
        # candidate flights only touched the tile with nodata: nothing to supervise, so no cube
        with open(summary_path, "w") as f:
            json.dump({"store": None, "version": BUILDER_VERSION, "n_flights": 0, "errors": {}}, f)
        print("NO FLIGHTS WITH VALID PIXELS - skipping\nDONE", flush=True)
        return
    stage("static", lambda: load_static(fine, bbox_ll))
    stage("gridmet", lambda: load_gridmet(coarse, dates))
    stage("modis", lambda: load_modis(fine, coarse, bbox_ll, dates))
    stage("s1", lambda: load_s1(fine, bbox_ll, dates, bin_centers))
    stage("s2", lambda: load_s2(fine, bbox_ll, dates, bin_starts))
    stage("snodas", lambda: load_snodas(coarse, dates))

    with timed("write_zarr"):
        cf, cc = fine.coordinates, coarse.coordinates
        coords = {
            "y": cf["y"].values, "x": cf["x"].values,
            "yc": cc["y"].values, "xc": cc["x"].values,
            "step": np.arange(N_BINS), "step_start": ("step", bin_starts.values),
            "step_center": ("step", bin_centers.values), "day": dates.values, "s2_band": S2_BANDS,
        }
        dv = {}
        enc = {}
        comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
        fchunk = (N_BINS, 160, 160)

        def add(name, dims, data, chunks, **attrs):
            dv[name] = (dims, data, attrs)
            enc[name] = {"compressor": comp, "chunks": chunks}

        if results["aso"]:
            fl = results["aso"]
            fdates = pd.DatetimeIndex([f[1] for f in fl])
            coords["flight"] = np.arange(len(fl))
            coords["flight_date"] = ("flight", fdates.values)
            coords["flight_name"] = ("flight", np.array([f[0] for f in fl], dtype=str))
            v4_path = STORAGE / "temporal_v0" / "v4_flights.json"
            v4 = set(json.load(open(v4_path))) if v4_path.exists() else set()
            # True if the flight is part of the original single-date dataset (subsets_v4, 233 flights)
            coords["flight_in_v4"] = ("flight", np.array([f[0] in v4 for f in fl]))
            coords["flight_step"] = ("flight", ((fdates - start).days // BIN_DAYS).astype("int16"))
            add("aso_sd", ("flight", "y", "x"), to_i16(np.stack([f[2] for f in fl]), 100), (1, 160, 160),
                units="cm", scale=0.01, nodata=I16_NODATA)
        if results["s1"]:
            vv, vh, s1d, off_vv, off_vh = results["s1"]
            add("s1_vv", ("step", "y", "x"), to_i16(vv, 100), fchunk, units="dB*100", scale=0.01, nodata=I16_NODATA)
            add("s1_vh", ("step", "y", "x"), to_i16(vh, 100), fchunk, units="dB*100", scale=0.01, nodata=I16_NODATA)
            coords["s1_date"] = ("step", s1d)
            if off_vv is not None:
                add("s1_snowoff_vv", ("y", "x"), to_i16(off_vv, 100), (640, 640), units="dB*100", scale=0.01, nodata=I16_NODATA)
                add("s1_snowoff_vh", ("y", "x"), to_i16(off_vh, 100), (640, 640), units="dB*100", scale=0.01, nodata=I16_NODATA)
        if results["s2"]:
            s2, scl, s2d, baseline, clear_frac = results["s2"]
            add("s2", ("step", "s2_band", "y", "x"), s2, (N_BINS, 1, 160, 160), units="raw L2A DN (see s2_baseline for BOA offset)", nodata=0)
            add("s2_scl", ("step", "y", "x"), scl, fchunk, nodata=0)
            coords["s2_date"] = ("step", s2d)
            coords["s2_baseline"] = ("step", baseline)
            coords["s2_clear_fraction"] = ("step", clear_frac)
        if results["static"]:
            for name, arr in results["static"].items():
                add(name, ("y", "x"), arr.astype("float32"), (640, 640))
        cchunk = (len(dates), 32, 32)
        if results["snodas"]:
            sd, swe = results["snodas"]
            add("snodas_sd", ("day", "yc", "xc"), to_i16(sd, 1), cchunk, units="mm", scale=0.001, nodata=I16_NODATA)
            add("snodas_swe", ("day", "yc", "xc"), to_i16(swe, 1), cchunk, units="mm", scale=0.001, nodata=I16_NODATA)
        if results["gridmet"]:
            g = results["gridmet"]
            add("tmmn", ("day", "yc", "xc"), to_i16(g["tmmn"], 10), cchunk, units="K*10", scale=0.1, nodata=I16_NODATA)
            add("tmmx", ("day", "yc", "xc"), to_i16(g["tmmx"], 10), cchunk, units="K*10", scale=0.1, nodata=I16_NODATA)
            add("pr", ("day", "yc", "xc"), to_i16(g["pr"], 10), cchunk, units="mm*10", scale=0.1, nodata=I16_NODATA)
            add("srad", ("day", "yc", "xc"), to_i16(g["srad"], 10), cchunk, units="W m-2*10", scale=0.1, nodata=I16_NODATA)
        if results["modis"]:
            m, mc = results["modis"]
            add("modis_ndsi_sc", ("day", "yc", "xc"), m, cchunk, units="NDSI snow cover 0-100", nodata=255)
            add("modis_valid_count", ("day", "yc", "xc"), mc, cchunk, units="valid 500 m obs out of 4")

        ds = xr.Dataset(dv, coords=coords)
        ds.attrs.update(tile_id=int(tile_id), split=split, site=site, water_year=int(wy), epsg=int(epsg),
                        crs_wkt=fine.crs.to_wkt(), bounds=list(bounds), bin_days=BIN_DAYS,
                        failed_stages=json.dumps(sorted(errors)))
        if out_path.exists():
            shutil.rmtree(out_path)
        ds.to_zarr(out_path, mode="w", encoding=enc, consolidated=True)

    size = sum(f.stat().st_size for f in out_path.rglob("*") if f.is_file())
    per_var = {}
    for v in ds.data_vars:
        p = out_path / v
        per_var[v] = {
            "compressed_mb": round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6, 2),
            "raw_mb": round(ds[v].nbytes / 1e6, 2),
        }
    summary = {
        "store": str(out_path), "version": BUILDER_VERSION, "total_seconds": round(time.time() - t_start, 1), "timings_s": TIMINGS,
        "compressed_mb": round(size / 1e6, 1), "raw_mb": round(sum(v["raw_mb"] for v in per_var.values()), 1),
        "per_variable": per_var, "notes": NOTES, "errors": errors,
        "n_flights": len(results["aso"]) if results["aso"] else 0,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_variable", "errors")}, indent=2, default=str), flush=True)
    print("DONE" if not errors else f"DONE WITH FAILED STAGES: {sorted(errors)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile-id", type=int, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--name", default=None, help="store name (default {site}_utm{zone}n_tile{id}_wy{wy})")
    ap.add_argument("--bounds", type=float, nargs=4, required=True, help="xmin ymin xmax ymax (pixel edges, UTM m)")
    ap.add_argument("--epsg", type=int, required=True)
    ap.add_argument("--wy", type=int, required=True)
    ap.add_argument("--out-root", default=str(STORAGE / "temporal_v0"))
    a = ap.parse_args()
    build(a.tile_id, a.split, tuple(a.bounds), a.epsg, a.wy, a.out_root, a.site)
