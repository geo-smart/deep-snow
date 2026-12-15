# Decisions: spatio-temporal dataset (`temporal_v0`)

Decisions made on 2026-11-21 while designing a dataset for a spatio-temporal snow depth model.
Context: the single-date CNN (ResDepth, R² 0.87 on `data/test_tiles`) uses no temporal
information beyond day of water year. An earlier attempt to add time by feeding the model its own
prior-period prediction did not beat the baseline (`chats/03_results_prior_pred_sd.md`). The goal
is a trained spatio-temporal model in time for AGU (early December 2026), so choices favour
options that are fast and robust to build.

Implementation details are in [`docs/implementation/temporal-dataset.md`](../implementation/temporal-dataset.md).

## 1. Sparse supervision on input sequences

**Decision.** Each sample is a sequence of inputs through the water year. Loss is computed only
at time steps where an airborne lidar flight exists.

**Why.** Inputs are available all season; labels are single snapshots. Papers that use temporal
networks for snow (e.g. Pflug et al., 2025) train against dense daily targets, which we do not have.

## 2. One cube per (32 km tile, water year)

**Decision.** Replace "one file per (flight, 128 px window)" with one cube per tile and water
year, on the existing 32 km train/val/test tiles (640×640 px at 50 m). Every flight that touches
the tile in that water year is stored as a label. Training draws random 128 px crops.

**Why.**
- Flights over the same tile share one input sequence, so a sequence can carry several labels.
- The train/val/test split is unchanged, so results stay comparable with the baseline.
- Random crops are better augmentation than fixed windows.

**Alternative rejected.** Keeping the existing 128 px windows and attaching a sequence to each:
duplicates inputs across flights and cannot share labels.

## 3. Time axis: 14-day bins, October 1 to early August

**Decision.** 22 bins of 14 days starting October 1 (ending August 4). Fixed bins, not bins
anchored to each flight date.

**Why.**
- 14 days matches the acquisition window the existing dataset uses around each flight and
  guarantees at least one Sentinel-1 pass per bin from a 12-day repeat orbit.
- Fixed bins let all flights in a tile-year share one sequence.
- The original proposal ended July 1; that would have dropped 19 flights (16 in July, 3 in
  August). Extending to early August keeps all but 3 mid-August 2017 flights.

**Cost.** A flight can be up to 7 days from its bin centre. Daily coarse inputs (decision 5)
partly offset this.

## 4. Causal model

**Decision.** A prediction at step k may use inputs from steps ≤ k only.

**Why.** Predictions must be possible in near-real time, as with the current package.

**Consequence.** Inputs that depend on the future of the same season are excluded. In particular
the snow disappearance date is used only as a multi-year median (a static climatology), never the
value for the year being predicted.

## 5. Two resolutions: 50 m per-bin and 1 km daily

**Decision.** Satellite imagery, terrain and labels are stored at 50 m, one value per bin.
Coarse products (SNODAS, meteorology, MODIS snow cover) are stored daily on a 1 km grid aligned to
the tile (32×32, an exact 20:1 factor of the fine grid).

**Why.**
- Daily coarse data is tiny, and upsampling by an integer factor on the GPU is trivial.
- Per-bin features (mean temperature, degree-days, accumulated precipitation and snowfall,
  water-year-to-date totals) are derived at load time and can be changed without rebuilding.
- The exact flight-date value of coarse inputs can be used at label steps.

## 6. Inputs

| Input | Decision | Why |
|---|---|---|
| Sentinel-1 VV/VH | One pass per bin, descending passes, one relative orbit per tile-year, plus the September snow-off image | Same-orbit series keeps backscatter changes interpretable |
| Sentinel-2 | Clearest day per bin; blue, green, red, NIR, SWIR1, SWIR2 and the scene classification | Covers the bands the baseline uses (blue, SWIR1, NDSI) plus common indices |
| Gaps | Kept, with validity information per step | The model should learn to bridge cloudy or missing steps rather than discard pixels |
| SNODAS | Daily depth and SWE | Existing baseline input; daily is cheap |
| MODIS snow cover | Daily Terra MOD10A1, gaps kept | Pflug et al.'s most informative input alongside temperature |
| Meteorology | gridMET daily min/max temperature, precipitation, shortwave | See decision 7 |
| Static | Elevation, slope, aspect, curvature, TPI, forest cover | Existing baseline inputs |
| Still to add | Median snow disappearance date (as in Mirza et al., 2025, but as a climatology); PRISM precipitation normals (Pflug et al.'s climatology input) | Static, can be appended without rebuilding |

## 7. gridMET rather than ERA5-Land

**Decision.** Use gridMET for meteorology.

**Why.**
- 4 km with PRISM's orographic precipitation structure; ERA5-Land precipitation is effectively
  ~31 km and smooth in mountains.
- Whole-CONUS yearly files over plain HTTP: hours to acquire, no queue.
- 1–2 day latency suits near-real-time use.
- All flights and the package's domain are within CONUS.

**Trade-off.** gridMET is CONUS-only and is "reanalysis-derived" (NLDAS-2/NARR + PRISM) rather
than a reanalysis. ERA5-Land would be the choice for global transferability. Because coarse data
are stored separately, it can be swapped in later without rebuilding the Sentinel data.

## 8. Storage format

**Decision.** Zarr, one store per tile-year, scaled integers, zstd compression, fine arrays
chunked `(22, 160, 160)`.

**Why.**
- The existing files are uncompressed NetCDF with float64/int64 arrays and 39 variables, of which
  11 are used (3.4 MB per 128 px sample, 51 GB total).
- A random 128 px crop touches at most 4 chunks per variable.
- The whole dataset (~45 GB) fits in the page cache of the training machine.
- Disk budget is a few hundred GB at most.

## 9. Use all flights in the archive

**Decision.** Use every flight in `ASO_50m_SD_cleaned.zip` that falls in the time window (249 of
252), not only the 233 in the existing dataset.

**Why.** The 233 were selected for having a Sentinel-1 overpass near the flight date. A temporal
model does not need that.

**Safeguard.** Each flight carries a `flight_in_v4` flag so comparisons with the baseline can be
restricted to the original 233.

## 10. Sentinel-2 processing-baseline offset: store raw, correct at load time

**Decision.** Store raw Sentinel-2 values plus the processing baseline of each step.

**Why.** Scenes processed with baseline ≥ 04.00 (acquisitions from late January 2022) carry a
+1000 offset. The existing `subsets_v4` dataset does not correct for it: sampled dark-pixel levels
in blue are 200–430 for 2016–2021 flights and 1070–1180 for 2022–2023 flights. Keeping raw values
and the baseline lets the correction be applied (or deliberately not applied, to reproduce the
baseline's behaviour) when loading.

**Open.** Whether to correct the existing dataset and inference pipeline has not been decided.

## Proposed successor (2026-11-27, not built)

A dataset with one step per observation day (every usable Sentinel-2 acquisition, Sentinel-1 pass
and lidar flight), deferred until after AGU:
[`temporal-dataset-observation-steps-proposal.md`](temporal-dataset-observation-steps-proposal.md).
