# Proposal: a temporal dataset with one step per observation day

Discussed 2026-11-27. **Not built; deferred until after AGU** for lack of time. This note records
the idea, the choices the user has made so far, the open choices, and the cost estimates, so the
work can be picked up later. Current dataset: [`temporal-dataset.md`](temporal-dataset.md)
(`temporal_v0`: 22 fixed 14-day steps per water year).

## Motivation

The aim is a model that can produce a prediction every day from whatever satellite acquisitions
are available. `temporal_v0` falls short of that in three ways:

- Flights are assigned to fixed 14-day bins, so a label can be up to a week from the bin centre and
  from the selected images. This is the one cause of bias with direct evidence (per-flight bias
  tracks the offset; effect about ±0.05–0.1 m). It was not the intended design.
- One Sentinel-2 image is kept per bin (22 per water year) out of roughly 120 acquisition days.
- Between-flight evaluation at stations uses 22 points per station-year where daily records exist.

## Design

A literal daily axis (about 308 steps, October 1 to early August) is not needed and is expensive:
training sends gradients back through the whole season (the w1 network uses 17.6 GB at 22 steps),
an April label would have to teach October through about 180 steps, and most days carry no new
image. The proposed form runs a step only when something new is observed.

**Steps.** One step for each day that has any of:

1. a Sentinel-2 acquisition that is usable (see threshold below);
2. a Sentinel-1 pass of the tile's chosen orbit;
3. a lidar flight.

Observations falling on the same day share a step. Rule in one sentence: one step for each day
something new was observed.

**Inputs at a step.** The satellite data acquired that day, with validity masks for what is
absent; weather (and SNODAS, if used) aggregated over the interval since the previous step
(sums of precipitation, snowfall and degree-days; means where appropriate); static inputs as now.
Elapsed time is carried by the interval totals, not by an image-age input (the user does not want
image-age inputs).

**Labels.** Lidar on the exact flight day.

**Prediction on any day.** Add a step on that day with no image. The product is therefore daily
although training steps are irregular.

**Training cost.** Sequences would be about 80–130 steps in years with two Sentinel-2 satellites.
Proposed: train on a random subset of about 30 steps per sample, always including the flight days,
and use every step at prediction time. This keeps cost near today's and exposes the model to
varying image availability. Alternative at more engineering cost: a daily memory at 1 km driven by
weather, updated by the full-resolution network only on image days.

**Output.** Predicting each step's change in depth and summing (`--increment`, implemented but
never run) becomes more natural with dated steps and interval weather.

## Choices made by the user (2026-11-27)

- Lidar flights always get their own step.
- A Sentinel-2 day is usable at a clear fraction of roughly 10–20% (the exact value to be chosen
  from measured step counts); "not totally cloudy" is the intent. The current builder's limit is 2%.
- Sentinel-1 steps are of interest (cost below); not yet decided.

## Open choices

- **Clear-fraction threshold:** 10% or 20%. Proposed first step: run the cloud-mask screen on about
  ten tile-years (about ten minutes) and report step counts at both, for one- and two-satellite
  years.
- **Sentinel-1:** own steps (proposed) or attached to the nearest optical step. Proposed to keep
  the single descending orbit per tile, since backscatter from different viewing geometries is
  not comparable over steep terrain without further correction.
- **L1C or L2A reflectance** (below).
- How the test/validation comparison with `temporal_v0` models and the released model is kept
  (same tiles and flights; scoring scripts assume 22 steps).

## Sentinel-2 L1C in place of L2A

Raised by the user, who has seen artifacts with cloud and snow in L2A.

For:
- ESA's known-issues list for L2A includes over-detection of cloud over bright targets, shaded
  cloud assigned to snow, and terrain over-correction in shaded areas. A validation of the
  operational processor reported about 95% balanced accuracy for the scene classification on
  snow-free scenes and about 77% on scenes with snow, with thin cirrus often labelled as snow.
- L1C is one consistent top-of-atmosphere product; L2A depends on the correction version, which
  has changed over the years.

Against, or to solve:
- L1C has no scene classification. We use it to select usable days and as a per-pixel mask.
  Options: keep the L2A classification for screening only, or use a separate cloud product.
- Access. The builder reads small windows of cloud-optimized L2A files from Planetary Computer.
  Planetary Computer is believed not to host L1C (**not verified**). Confirmed alternatives are
  less convenient: the AWS L1C bucket is requester-pays; Copernicus Data Space serves whole
  granules. Either could turn a one-day build into several days. Earth Engine would serve L1C
  resampled to the 50 m grid in small requests and has a cloud-probability product better suited
  to snow, but needs the user's account.
- The prediction workflow of the released pipeline reads L2A and would have to change as well.

Proposed before deciding: for a handful of scenes with known artifacts, pull both products and
compare the inputs the model relies on most (blue, SWIR1, NDSI). An hour or two once access is
settled. Whether the user has Earth Engine access was asked and not yet answered.

Sources: ESA Sentinel-2 anomalies and product features
(https://sentinel.esa.int/web/sentinel/technical-guides/sentinel-2-msi/anomalies-and-product-features);
AWS registry of open data, Sentinel-2 (https://registry.opendata.aws/sentinel-2/); Copernicus Data
Space Sentinel-2 documentation
(https://documentation.dataspace.copernicus.eu/Data/SentinelMissions/Sentinel2.html).

## Cost estimates

Basis: the `temporal_v0` build took 8.0 hours for 416 tile-years with four workers (about 280 s per
tile-year, 38 GB). The builder already downloads the cloud mask of every Sentinel-2 acquisition
day to choose one per bin. One log examined (Animas tile 25, WY2021): 124 acquisition days, 22
downloaded, band download 67 s; the chosen Sentinel-1 orbit had 28 passes.

| Item | Estimate | Confidence |
|---|---|---|
| Usable Sentinel-2 days per tile-year at 10–20% clear | 50–80 (about half in WY2016–2017) | guess, not measured |
| Sentinel-1 steps, one orbit | 26–50 | from one log and the revisit cycle |
| Total steps per tile-year | about 80–130 | follows from the above |
| Tile-year build time | 8–10 min (now 4.7) | scaled from one log |
| Full build, L2A from Planetary Computer | 16–24 h unattended | moderate |
| Storage | 100–150 GB (now 38) | moderate; within budget |
| Extra build cost of Sentinel-1 steps | negligible | all passes are already downloaded |

Work, in order: builder changes (half a day with tests); full build (16–24 h, network and CPU
only); loader for variable-length sequences, interval weather, flight-day labels, new
normalization statistics (about a day); model and training changes for longer sequences (half a
day to a day); scoring scripts for lidar and daily stations (half a day); first full training run
(1–2 days). About a week to a first comparable result. More transient download failures should be
expected than in the first build (nine partial tile-years then); the builder is restartable.

## Expected benefit

Reasonably confident: better behaviour between flights, a much stronger station evaluation (daily),
and a smaller timing-related bias. Not promised: a large drop in error at flight dates. The
remaining error is concentrated in deep, wind-affected snow that none of these inputs observe.
