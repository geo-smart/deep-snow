# Decisions: experiment matrix for spatial and temporal context

Agreed on 2026-11-22. Goal: the best near-real-time snow depth model for the western US, using
all information available in near-real time, and an understanding of *how* snow depth's
autocorrelation in space and time is best exploited: by engineered features, by architecture
that learns it ("natural"), or by both. Implementation is in
`scripts/temporal/temporal_model.py`, `train_temporal.py` (`--spatial`, `--temporal`) and
`run_grid.sh`.

## Why a matrix

The first two models (`run01`: CNN with memory; `run02_notemporal`: the same without memory)
tied on validation (0.37 m RMSE, R² 0.915). Both received engineered season history (running
totals and SNODAS), so the comparison could not say whether temporal information matters, only
that learned memory added nothing on top of engineered memory at flight dates. Answering the
general question needs both kinds of context varied independently, in space as well as time.

## Design

Two variables, four levels each, fully crossed (16 models).

| Level | Spatial context | Temporal context |
|---|---|---|
| `none` | per-pixel network; the pixel's own satellite values, elevation, forest cover | current step only |
| `eng` (engineered) | per-pixel network + terrain derivatives + filter bank | + running totals and SNODAS |
| `nat` (natural) | CNN, no terrain derivatives, no filter bank | memory across steps, no totals, no SNODAS |
| `nateng` (both) | CNN + terrain derivatives + filter bank | memory + totals + SNODAS |

Definitions:

- **Terrain derivatives** are slope, northness, eastness, curvature and TPI. They are computed
  from a window of the elevation model, so they count as engineered spatial context and are
  removed at the `none` and `nat` levels. (TRI is not among the inputs.)
- **Filter bank**: fixed, not learned, window statistics. Mean and standard deviation in 150 m,
  450 m, 1 km and 2 km windows of elevation, slope, northness, eastness, forest cover,
  Sentinel-2 blue, SWIR1 and NDSI, Sentinel-1 VV and VH, and the two validity masks; plus
  elevation minus window mean (TPI at each scale) and the east–west and north–south gradients of
  the window-mean elevation. 108 features. Windows are truncated at the edge of the array the
  model sees, as a CNN's context is.
- **Engineered temporal context** is the water-year-to-date totals of precipitation, snowfall
  and positive degree-days, and SNODAS depth and SWE. SNODAS is treated as engineered memory:
  it is a snowpack state integrated through the season.
- **Natural temporal context** is a GRU run forward through the 14-day steps: convolutional at
  the three coarser U-Net levels for the CNN, per-pixel for the per-pixel network.
- **Current-step inputs kept at every level**: Sentinel-1 (and its snow-off image), Sentinel-2,
  per-step weather (mean temperature, degree-days, precipitation, snowfall, shortwave), MODIS
  snow cover, PRISM annual normal, elevation, forest cover, day of water year.

Everything else is identical across cells: data, crop sampling, loss, schedule (40 epochs of
3,000 crops, batch 8), seed. The crops are drawn from the same distribution but are not the
same sequence in every cell. The full protocol is in
[`docs/implementation/experiment-matrix.md`](../implementation/experiment-matrix.md).

## Decisions and their reasons

- **SNODAS is allowed in the final model** (it is available in near-real time) and belongs to
  the engineered temporal level; it does not get its own axis.
- **Natural without engineered is its own level** on both axes, so the matrix can answer
  whether learning can replace engineering, not only whether it adds to it.
- **Strict nesting.** The `nateng` CNN also receives the filter bank. The three earlier CNN runs
  (`run01`, `run02_notemporal`, `g1_cnn_tnone_nosnodas`) had terrain derivatives but no filter
  bank, so they are kept as references and not used as matrix cells.
- **Stations are for evaluation only** for now. Whether to use them as inputs or labels is a
  separate question.

## Known limits

- **"Spatial: none" still sees coarse context.** SNODAS, weather, MODIS and PRISM are 1 km
  fields, so "none" means no context finer than about 1 km.
- **Model sizes differ**: per-pixel 0.1–0.4 M parameters, CNN 2.0 M, CNN with memory 6.6 M.
  Each is judged adequate for its job; sizes are reported with results.
- **One seed per cell.** Validation RMSE moves by about ±0.02 m between epochs; differences
  smaller than that need a second seed before being claimed.
- **Flight timing within the 14-day bin is not handled** in any cell. It biases melt-season
  predictions low when the inputs are later than the flight; it affects all cells alike.
- **Labels are dense in space and sparse in time** (2–8 labelled steps per sequence), which
  limits what the natural temporal level can learn.

## Evaluation (same for every cell)

Primary lidar metrics (decided 2026-11-23): the median and the NMAD of the residuals (predicted −
lidar) on pixels where the lidar shows snow (depth ≥ 0.01 m). The median measures systematic
error and the NMAD random error, which RMSE mixes. RMSE, MAE and R² are kept as secondary.

1. Lidar at flight dates on the test tiles, on the pixels shared with the released model
   (since 2026-11-23 the recommended single model of the GitHub workflows, not the ensemble)
   (`compare_released_vs_temporal.py`), including error by depth class.
2. Stations through the season, all steps (`evaluate_snotel.py`), which scores the steps
   between flights.
3. Validation loss history from training.

Results, the caveat on station scores for models that receive SNODAS, and the decisions that
followed are in [`experiment-matrix-results.md`](experiment-matrix-results.md).

Not yet automated: error split by whether Sentinel data was available at the step.
