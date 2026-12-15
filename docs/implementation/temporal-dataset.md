# Implementation: spatio-temporal dataset (`temporal_v0`)

How the dataset described in [`docs/decisions/temporal-dataset.md`](../decisions/temporal-dataset.md)
is built and stored. Written 2026-11-21, when the first full build was launched.

## Where things are

| What | Path |
|---|---|
| Tile-year builder | `scripts/temporal/build_tile_year.py` |
| Manifest builder | `scripts/temporal/make_manifest.py` |
| Full-build driver | `scripts/temporal/build_all.py` |
| Output root | `/mnt/storage/brencher/repos/deep-snow/data/temporal_v0/` |
| Cubes | `temporal_v0/{train,val,test}/{site}_utm{zone}n_tile{id}_wy{year}.zarr` |
| Per-cube summary | same name with `_summary.json` (timings, sizes, coverage, failed stages) |
| Manifest | `temporal_v0/manifest.json`, `manifest_report.json`, `v4_flights.json` |
| Build progress | `temporal_v0/build_status.json`, `temporal_v0/build_all.log`, `temporal_v0/logs/{name}.log` |
| Lidar source | `/mnt/storage/brencher/repos/deep-snow/data/ASO_50m_SD_cleaned.zip` (read in place) |
| gridMET cache | `/mnt/storage/brencher/repos/deep-snow/data/gridmet/{var}_{year}.nc` |
| SNODAS cache | `data/cache/snodas/SNODAS_{YYYYMMDD}.tar` (`.missing` marks days NSIDC does not have) |

Python environment: `/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python`.

## Running

```bash
PY=/mnt/working/brencher/sw/miniconda3/envs/deep-snow/bin/python

# 1. manifest (only needed again if tiles or flights change)
$PY scripts/temporal/make_manifest.py

# 2. full build, detached from the terminal
setsid nohup $PY -u scripts/temporal/build_all.py --workers 4 --passes 3 \
    > /mnt/storage/brencher/repos/deep-snow/data/temporal_v0/build_all.log 2>&1 < /dev/null &

# progress
cat  /mnt/storage/brencher/repos/deep-snow/data/temporal_v0/build_status.json
tail /mnt/storage/brencher/repos/deep-snow/data/temporal_v0/build_all.log

# one tile-year by hand
$PY scripts/temporal/build_tile_year.py --tile-id 85 --split train --site Tuolumne \
    --bounds 274300 4184700 306300 4216700 --epsg 32611 --wy 2023
```

The driver is resumable: rerunning it skips tile-years whose summary has the current
`BUILDER_VERSION` and no failed stages. Bump `BUILDER_VERSION` in `build_tile_year.py` to force a
rebuild after changing the builder. To stop a build: `pkill -f build_all.py; pkill -f build_tile_year.py`.

## Manifest: tiles, splits, tile-years

The 32 km tile shapefiles used by `notebooks/dataset_prep/subset.ipynb` (`data/tiles/*_32km.shp`)
are not on disk, so `make_manifest.py` recovers tiles from existing files:

- Tile id and split come from the filenames and directories of `subsets_v4/{train,val,test}` and
  `data/test_tiles`. A tile is keyed by (UTM zone, tile id); the zone comes from the flight's
  folder in the lidar archive.
- Tiles form a regular 32 km lattice per UTM zone. The lattice phase is estimated per zone: the
  phase modulo the 6.4 km window pitch is the mode of window origins rounded to 50 m, and the
  remaining 5×5 ambiguity is resolved by requiring every tile's windows (assigned by window
  centre) to fall in one cell. Result: zone 10 (23450, 25950), zone 11 (18300, 24700),
  zone 12 (8400, 10900), zone 13 (5150, 8300), in metres modulo 32000, with no tile spanning
  more than one cell.
- Flights are not all on the same 50 m lattice (offsets from sub-pixel to about one pixel), so
  window origins in `subsets_v4` jitter around the tile lattice. The cubes use one canonical
  lattice per zone; off-lattice flights are resampled onto it bilinearly.
- A tile-year is created for each tile and water year with at least one flight whose raster
  bounding box intersects the tile and whose date is inside the time window. If none of those
  flights has valid pixels in the tile, the builder writes a summary with `n_flights: 0` and no cube.

Counts: 151 tiles (120 train, 15 val, 16 test); 416 candidate tile-years (316 train, 51 val,
49 test); by water year 2016: 27, 2017: 18, 2018: 33, 2019: 42, 2020: 22, 2021: 54, 2022: 92,
2023: 128. The archive has 252 flights; 249 are used (19 of them not in `subsets_v4`); 3 flights
from 15–16 August 2017 fall outside the time window.

## Cube layout

Grids (tile bounds are pixel edges in the zone's UTM CRS, stored in the `bounds` and `crs_wkt` attributes):

- fine: `y`, `x`, 640×640 at 50 m
- coarse: `yc`, `xc`, 32×32 at 1 km, same extent

Time:

- `step` 0–21: 14-day bins from October 1 of the previous calendar year; `step_start`, `step_center`
- `day`: 308 daily timestamps over the same span
- `flight`: one entry per lidar flight, with `flight_date`, `flight_name`, `flight_step`
  (`(flight_date − Oct 1) // 14`) and `flight_in_v4` (flight is one of the original 233)

Variables (stored as raw integers; open with `mask_and_scale=False` and apply `scale`/`nodata` from
the variable attributes):

| Variable | Dims | Type | Stored unit | Nodata |
|---|---|---|---|---|
| `aso_sd` | flight, y, x | int16 | cm | −32768 |
| `s1_vv`, `s1_vh` | step, y, x | int16 | dB × 100 | −32768 |
| `s1_snowoff_vv`, `s1_snowoff_vh` | y, x | int16 | dB × 100 | −32768 |
| `s2` | step, s2_band, y, x | uint16 | raw L2A value | 0 |
| `s2_scl` | step, y, x | uint8 | scene classification | 0 |
| `elevation`, `slope`, `aspect`, `curvature`, `tpi`, `fcf` | y, x | float32 | m, degrees, –, –, m, fraction | NaN |
| `snodas_sd`, `snodas_swe` | day, yc, xc | int16 | mm | −32768 |
| `tmmn`, `tmmx` | day, yc, xc | int16 | K × 10 | −32768 |
| `pr` | day, yc, xc | int16 | mm × 10 | −32768 |
| `srad` | day, yc, xc | int16 | W m⁻² × 10 | −32768 |
| `modis_ndsi_sc` | day, yc, xc | uint8 | NDSI snow cover 0–100 | 255 |
| `modis_valid_count` | day, yc, xc | uint8 | valid 500 m observations (0–4) | – |
| `prism_ppt_monthly` | month, yc, xc | uint16 | mm (calendar month 1–12) | 65535 |
| `prism_ppt_annual` | yc, xc | uint16 | mm | 65535 |

Per-step coordinates: `s1_date`, `s2_date` (NaT when the bin is empty), `s2_baseline`
(processing baseline), `s2_clear_fraction`. `s2_band` is `B02, B03, B04, B08, B11, B12`.

Encoding: Zarr v2, Blosc zstd level 5 with byte shuffle. Fine per-step arrays are chunked
`(22, 160, 160)` (`s2`: `(22, 1, 160, 160)`), labels `(1, 160, 160)`, static arrays and coarse
arrays one chunk each.

## How each source is built

Each source is an isolated stage. A stage that fails is logged, recorded in the summary's
`errors`, and left out of the cube; the driver rebuilds such tile-years on later passes.
Network calls are retried up to 4 times with increasing waits.

- **Lidar (`aso`).** Every flight in the zone's archive folder dated in the window whose bounds
  intersect the tile. Negative values are masked; rasters are resampled bilinearly to the fine grid.
- **Sentinel-1 (`s1`).** Planetary Computer `sentinel-1-rtc`, searched from August 27 (to
  include the snow-off image) to the end of the window. Descending passes only (acquisition hour
  after 11 UTC, as in the existing pipeline). Loaded at 50 m with `odc.stac`, grouped by absolute
  orbit. The relative orbit with the best mean tile coverage is used (ties: more acquisitions).
  Per bin: the acquisition within ±7 days of the bin centre with the best coverage, then nearest in
  time. Snow-off: same rule within ±14 days of September 10. Non-positive values are masked;
  values are converted to dB.
- **Sentinel-2 (`s2`).** Planetary Computer `sentinel-2-l2a`. The scene classification is loaded
  first for every solar day; the clear fraction is the share of pixels classed vegetation,
  not-vegetated, water or snow/ice. Per bin: the clearest day (ties within 5%: nearest the bin
  centre); bins whose best day is under 2% clear are left empty. Only the selected days' bands are
  then loaded. No cloud masking is applied to the stored bands; `s2_scl` carries the mask.
- **Static (`static`).** Copernicus GLO-30 DEM resampled bilinearly to 50 m; slope, aspect,
  curvature and TPI from `xdem`, as in `subset.ipynb`; forest cover fraction from the cached
  `data/cache/fcf/wus_fcf.tif`.
- **gridMET (`gridmet`).** Yearly CONUS files from `northwestknowledge.net/metdata/data/`,
  resampled bilinearly from ~4 km to the 1 km grid.
- **MODIS (`modis`).** Planetary Computer `modis-10A1-061`, Terra only. `NDSI_Snow_Cover` is
  loaded at 500 m (nearest), values above 100 (cloud, night, water and other flags) are treated as
  invalid, and 2×2 blocks are averaged over valid observations only.
- **SNODAS (`snodas`).** Daily masked archives from NSIDC; depth (product 1036) and SWE (1034),
  resampled bilinearly to the 1 km grid. The driver downloads all needed days before the tile
  builds start, so workers only read the cache.
- **PRISM normals.** Appended after the build by `scripts/temporal/add_prism.py` (added
  2026-11-22): 1991–2020 precipitation normals at 800 m from `data.prism.oregonstate.edu`
  (12 monthly grids and the annual grid), resampled bilinearly to the 1 km grid. Two coastal
  Olympic tiles (USWAOL 35 and 69, WY2016) have 1 and 21 nodata cells.

## Full build (2026-11-21)

416 tile-years in the manifest: 388 cubes written (379 complete, 9 WY2016 cubes without
Sentinel-1 because the scenes have no VH band) and 28 skipped because the candidate flights
touch the tile only with nodata (their `_summary.json` has `"store": null`). 38 GB compressed,
8 hours with 4 workers.

## Measured on the prototype

Tuolumne tile 85 (train), water year 2023, built twice on 2026-11-21:

- Build time: 9 min on the first run, 5 min with SNODAS cached (Sentinel-2 2.5 min, SNODAS
  processing 73 s, MODIS 26 s, static 27 s, Sentinel-1 16 s).
- Size: 109 MB compressed, 180 MB raw. Sentinel-2 is 75 MB of that.
- Content: 14 flights from three basins (Tuolumne, Merced, Mono); Sentinel-1 in 21 of 22 bins;
  Sentinel-2 in 21 of 22 bins; SNODAS and gridMET complete; MODIS about 60% valid cells.
- Random 128 px crop of all fine variables across 22 steps: about 11 ms.
- Check against `subsets_v4` (Tuolumne 2023-04-27, one window): lidar depth identical;
  Sentinel-1 from the same acquisition r = 0.98; snow-off r = 0.98; SNODAS r = 0.95; elevation
  r = 0.9998.

Projected for the full build: about 45 GB and roughly 8–9 hours with 4 workers.

## Known issues and to-do

- **Sentinel-2 offset.** Raw values are stored; steps with `s2_baseline` ≥ 4.0 carry a +1000
  offset that the loader must handle. The existing `subsets_v4` data and the inference pipeline do
  not correct for it (see decision 10).
- **Static input still to add:** median snow disappearance date.
- **Sentinel-2 band cloud contamination.** A selected day can still be partly cloudy; the loader
  should mask with `s2_scl`.
- **Loader, model, training (added 2026-11-22).** `scripts/temporal/temporal_dataset.py`
  (35 input channels, normalization constants, sample index), `temporal_model.py` (causal U-Net
  with convolutional GRUs) and `train_temporal.py`. Runs are written to `temporal_v0/runs/<name>/`.
  Documented in [`temporal-model.md`](temporal-model.md).
- **Early water years.** Sentinel-1 and Sentinel-2 coverage is thinner in 2016–2017; expect more
  empty bins there. Per-cube summaries record how many bins were filled.
