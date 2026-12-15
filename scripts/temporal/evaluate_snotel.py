#!/usr/bin/env python
"""
Temporal model and the recommended single released deep-snow model against in situ snow depth (SNOTEL and California
CCSS stations) inside the test tiles, at every 14-day step of every test tile-year.

Stations: every station of the easysnowdata collection that falls inside a test tile. Daily
snow depth (SNWD, m) is screened (0-15 m, spikes, stuck sensor, dropouts; see screen()) and averaged over each 14-day bin (at least 7 valid
days). Model values are the mean of the 3 x 3 pixels (150 m) around the station. The released
model is run at every step from the cube inputs (see make_timeseries_figure.released_all_steps);
'sentinel_ok' marks steps where the station pixel has Sentinel-1 and cloud-free Sentinel-2.
SNODAS is the 1 km cell containing the station, averaged over the bin.

Outputs in <run>/: snotel_steps.csv (one row per station, water year and step),
snotel_station_years.csv (metrics per station-year), and a figure of station time series for
the cubes given with --plot.

Usage: python evaluate_snotel.py --run run01 --out FIG.png --plot CUBE [CUBE ...]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import zarr
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).parent))
import temporal_dataset as td  # noqa: E402
from temporal_model import TemporalUNet, build_model  # noqa: E402
import make_timeseries_figure as mtf  # noqa: E402

SNOTEL_DIR = td.ROOT / "snotel"
C_TEMPORAL, C_RELEASED, C_SNODAS, INK, MUTED, GRID, BG = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load_stations():
    """Station table (code, lon, lat, name, elevation) and daily SNWD (m) for stations inside test tiles."""
    s_csv, d_csv = SNOTEL_DIR / "stations_test_tiles.csv", SNOTEL_DIR / "snwd_test_tiles.csv"
    if s_csv.exists() and d_csv.exists():
        return pd.read_csv(s_csv, index_col=0), pd.read_csv(d_csv, index_col=0, parse_dates=True)
    import easysnowdata
    SNOTEL_DIR.mkdir(exist_ok=True)
    sc = easysnowdata.automatic_weather_stations.StationCollection()
    allst = sc.all_stations
    tiles = {}
    for p in sorted((td.ROOT / "test").glob("*.zarr")):
        a = zarr.open_consolidated(str(p), mode="r").attrs
        tiles[(a["epsg"], tuple(a["bounds"]))] = True
    inside = set()
    for (epsg, b) in tiles:
        x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(allst.geometry.x.values, allst.geometry.y.values)
        inside |= set(allst.index[(x > b[0]) & (x < b[2]) & (y > b[1]) & (y < b[3])])
    ids = sorted(inside)
    st = pd.DataFrame({"name": allst.loc[ids, "name"], "network": allst.loc[ids, "network"],
                       "elevation_m": allst.loc[ids, "elevation_m"], "lon": allst.loc[ids].geometry.x,
                       "lat": allst.loc[ids].geometry.y})
    sc.get_data(stations=ids, variables="SNWD", start_date="2015-10-01", end_date="2023-09-30")
    df = sc.data["SNWD"].to_pandas()
    if df.shape[0] == len(ids) and df.shape[1] != len(ids):
        df = df.T
    df.index = pd.to_datetime(df.index)
    st.to_csv(s_csv); df.to_csv(d_csv)
    return st, df


MIN_SEASON_DAYS = 60


def screen(v):
    """Basic screening of one season of daily station depth (m). Returns a copy with bad days as NaN.

    1. spikes: more than 0.4 m from the 11-day centred rolling median;
    2. stuck sensor: 10 or more identical consecutive values above 0.3 m;
    3. dropout: a fall of more than 1 m in one day masks the rest of the season;
    plus the flicker and minimum-season rules noted in the code.
    """
    s = pd.Series(v, dtype=float)
    # 0. flicker: a change of more than 1.5 m between consecutive observations masks both
    #    (e.g. Upper Burnt Corral in autumn 2018 alternates between 0 and the 4.5 m sensor ceiling)
    obs = s.dropna()
    jump = obs.diff().abs() > 1.5
    s[obs.index[(jump | jump.shift(-1, fill_value=False)).values]] = np.nan
    med = s.rolling(11, center=True, min_periods=4).median()
    s[(s - med).abs() > 0.4] = np.nan
    run = s.groupby((s != s.shift()).cumsum()).transform("size")
    s[(run >= 10) & (s > 0.3)] = np.nan
    filled = s.ffill()
    drop = np.flatnonzero((filled.shift() - filled).values > 1.0)
    if len(drop):
        s.iloc[drop[0]:] = np.nan
    # 4. a season with fewer than MIN_SEASON_DAYS usable days is not used at all
    if s.notna().sum() < MIN_SEASON_DAYS:
        s[:] = np.nan
    return s.values


def r2_rmse_bias(pred, obs):
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    d = pred - obs
    sst = ((obs - obs.mean()) ** 2).sum()
    return (1 - (d ** 2).sum() / sst if sst > 0 else np.nan), float(np.sqrt((d ** 2).mean())), float(d.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plot", nargs="*", default=[])
    a = ap.parse_args()
    run = td.ROOT / "runs" / a.run

    stations, snwd = load_stations()
    snwd = snwd.where((snwd >= 0) & (snwd <= 15))
    print(f"{len(stations)} stations inside test tiles; networks: {stations.network.value_counts().to_dict()}", flush=True)

    ck = torch.load(run / "best.pt", map_location="cuda", weights_only=False)
    td.NORM = ck["args"].get("norm", "v1")  # input normalization scheme the model was trained with
    model = build_model(len(ck["channels"]), ck["args"], keep=ck.get("keep")).cuda().eval()
    model.load_state_dict(ck["model"])
    import deep_snow.models
    from deep_snow.resources import get_default_single_model_path
    print(f"released baseline: single model {Path(get_default_single_model_path()).name}", flush=True)
    bmodels = []
    for mp in [get_default_single_model_path()]:
        m = deep_snow.models.ResDepth(n_input_channels=len(mtf.INPUT_CHANNELS_BASE), depth=5).cuda()
        m.load_state_dict(torch.load(mp, weights_only=True)); m.eval(); bmodels.append(m)
    td.CROP = td.TILE

    rows, daily, n_screened = [], {}, [0, 0]
    for cube_path in sorted((td.ROOT / "test").glob("*.zarr")):
        g = zarr.open_consolidated(str(cube_path), mode="r")
        at = g.attrs
        b, wy = at["bounds"], int(at["water_year"])
        tx, ty = Transformer.from_crs(4326, at["epsg"], always_xy=True).transform(stations.lon.values, stations.lat.values)
        here = [(sid, x, y) for sid, x, y in zip(stations.index, tx, ty) if b[0] < x < b[2] and b[1] < y < b[3]]
        if not here:
            continue
        pred_t = mtf.temporal_all_steps(model, cube_path)
        pred_r, ok_r = mtf.released_all_steps(g, bmodels, wy)
        sd = g["snodas_sd"][:]
        sd = np.where(sd == td.I16_NODATA, np.nan, sd * 0.001)
        aso, fsteps = g["aso_sd"][:], g["flight_step"][:]
        t0 = pd.Timestamp(f"{wy - 1}-10-01")
        days = pd.date_range(t0, periods=sd.shape[0], freq="D")
        for sid, x, y in here:
            col, row = int((x - b[0]) // 50), int((b[3] - y) // 50)
            r0, r1, c0, c1 = max(row - 1, 0), min(row + 2, td.TILE), max(col - 1, 0), min(col + 2, td.TILE)
            raw_d = snwd[sid].reindex(days).values.astype(float)
            obs_d = screen(raw_d.copy())
            n_screened[0] += int(np.isfinite(raw_d).sum() - np.isfinite(obs_d).sum()); n_screened[1] += int(np.isfinite(raw_d).sum())
            sn_d = sd[:, min(row // td.CF, 31), min(col // td.CF, 31)]
            daily[(cube_path.name[:-5], sid)] = (days, obs_d, sn_d)
            lidar = {}
            for f, s in enumerate(fsteps):
                w = aso[f, r0:r1, c0:c1]
                if 0 <= s < td.T and (w != td.I16_NODATA).all():
                    lidar[int(s)] = float(w.mean() * 0.01)
            for k in range(td.T):
                o = obs_d[14 * k:14 * k + 14]
                rows.append(dict(
                    cube=cube_path.name[:-5], station=sid, water_year=wy, step=k, date=t0 + pd.Timedelta(days=14 * k + 7),
                    snotel=float(np.nanmean(o)) if np.isfinite(o).sum() >= 7 else np.nan,
                    temporal=float(pred_t[k, r0:r1, c0:c1].mean()), released=float(pred_r[k, r0:r1, c0:c1].mean()),
                    snodas=float(np.nanmean(sn_d[14 * k:14 * k + 14])), sentinel_ok=bool(ok_r[k, r0:r1, c0:c1].mean() >= 0.5),
                    lidar=lidar.get(k, np.nan)))
        print(f"  {cube_path.name}: {len(here)} stations", flush=True)

    df = pd.DataFrame(rows)
    print(f"screening removed {n_screened[0]} of {n_screened[1]} station-days ({n_screened[0] / max(n_screened[1], 1):.1%})")
    df.to_csv(run / "snotel_steps.csv", index=False)
    v = df.dropna(subset=["snotel"])
    print(f"\n{v.groupby(['cube', 'station']).ngroups} station-years, {v.station.nunique()} stations, {len(v)} station-steps with observations")
    for label, sel in (("all steps", v), ("steps with Sentinel-1 and clear Sentinel-2 at the station", v[v.sentinel_ok]),
                       ("steps with snow at the station (SNOTEL > 0.1 m)", v[v.snotel > 0.1])):
        print(f"\n{label}: n = {len(sel)}")
        for m in ("temporal", "released", "snodas"):
            r2, rmse, bias = r2_rmse_bias(sel[m], sel.snotel)
            print(f"  {m:9s} R2 {r2:.3f}  RMSE {rmse:.3f} m  bias {bias:+.3f} m")
    sy = []
    for (cube, sid), grp in v.groupby(["cube", "station"]):
        if len(grp) < 10 or grp.snotel.max() < 0.3:
            continue
        rec = dict(cube=cube, station=sid, n=len(grp), peak_snotel=grp.snotel.max())
        for m in ("temporal", "released", "snodas"):
            rec[f"{m}_r2"], rec[f"{m}_rmse"], rec[f"{m}_bias"] = r2_rmse_bias(grp[m], grp.snotel)
        sy.append(rec)
    sy = pd.DataFrame(sy)
    sy.to_csv(run / "snotel_station_years.csv", index=False)
    print(f"\nper station-year ({len(sy)} with at least 10 observed steps and a 0.3 m peak): median R2 / median RMSE")
    for m in ("temporal", "released", "snodas"):
        print(f"  {m:9s} {sy[f'{m}_r2'].median():.3f} / {sy[f'{m}_rmse'].median():.3f} m")
    print(f"  temporal has lower RMSE than released in {(sy.temporal_rmse < sy.released_rmse).sum()} of {len(sy)} station-years")
    lid = v.dropna(subset=["lidar"])
    if len(lid):
        r2, rmse, bias = r2_rmse_bias(lid.lidar, lid.snotel)
        print(f"\nlidar vs SNOTEL at flight steps (n = {len(lid)}): R2 {r2:.3f} RMSE {rmse:.3f} bias {bias:+.3f}")
        for m in ("temporal", "released", "snodas"):
            r2, rmse, bias = r2_rmse_bias(lid[m], lid.snotel)
            print(f"  {m:9s} at the same steps: R2 {r2:.3f} RMSE {rmse:.3f} bias {bias:+.3f}")

    # figure: one panel per station for the requested cubes
    panels = [(c, s) for c in a.plot for (cc, s) in daily if cc == c]
    unusable = [(c, s) for c, s in panels if not np.isfinite(daily[(c, s)][1]).any()]
    for c, s in unusable:
        print(f"not plotted, station record unusable: {s} in {c}")
    panels = [p for p in panels if p not in unusable]
    if not panels:
        return
    ncol = 2
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.0 * nrow), squeeze=False, facecolor=BG)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for i, (ax, (cube, sid)) in enumerate(zip(axes.ravel(), panels)):
        days, obs_d, sn_d = daily[(cube, sid)]
        grp = df[(df.cube == cube) & (df.station == sid)]
        ax.set_facecolor(BG)
        ax.plot(grp.date, grp.released, color=C_RELEASED, lw=1.8, marker="o", ms=3.5, label="released model (every step)")
        bad = grp[~grp.sentinel_ok]
        ax.plot(bad.date, bad.released, ls="none", marker="o", ms=4.5, mfc=BG, mec=C_RELEASED, mew=1.2,
                label="   step without Sentinel coverage at the station")
        ax.plot(grp.date, grp.temporal, color=C_TEMPORAL, lw=1.8, marker="o", ms=3.5, label="temporal model (14-day steps)")
        ax.plot(days, obs_d, color=INK, lw=1.6, label="station snow depth (daily)")
        lid = grp.dropna(subset=["lidar"])
        ax.plot(lid.date, lid.lidar, ls="none", marker="D", ms=7, mfc=BG, mec=INK, mew=1.5, label="airborne lidar at the station", zorder=5)
        ax.set_ylim(0, None); ax.set_xlim(days[0], days[-1])
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        ax.set_ylabel("snow depth (m)", fontsize=8.5, color=MUTED)
        gv = grp.dropna(subset=["snotel"])
        st = stations.loc[sid]
        ax.set_title(f"{st['name']} ({sid.split('_')[0]}), {st.elevation_m:.0f} m — {cube.split('_')[0]} WY{cube[-4:]}",
                     fontsize=9.5, color=INK, loc="left")
        if len(gv) >= 5:
            rt, rr = r2_rmse_bias(gv.temporal, gv.snotel), r2_rmse_bias(gv.released, gv.snotel)
            ax.text(0.99, 0.97, f"R² / RMSE vs station\ntemporal {rt[0]:.2f} / {rt[1]:.2f} m\nreleased {rr[0]:.2f} / {rr[1]:.2f} m",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=MUTED, linespacing=1.4)
        if i == 0:
            handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(f"Snow depth at in situ stations inside test tiles ({a.run})", fontsize=12, color=INK, x=0.01, ha="left")
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="upper right", ncol=5, labelcolor=INK,
               bbox_to_anchor=(0.995, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(a.out, dpi=120, facecolor=fig.get_facecolor())
    print("saved", a.out)


if __name__ == "__main__":
    main()
