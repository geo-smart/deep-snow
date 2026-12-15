# Candidate models, 2026-11-24: design choices, runs and results

Follows the [experiment matrix](experiment-matrix-results.md) and the
[seed and SNODAS experiment](seed-snodas-experiment.md). Goal changed on 2026-11-24 from
attribution to building a single model that is clearly better than the released one; attribution
of gains to individual changes was deferred.

Sign convention used here and in all `scripts/temporal/` tables: residual = predicted − lidar.
The released model's own error-analysis notebook and figures use lidar − predicted. Figure
histograms from `make_tile_comparison_figure_temporal.py` also use lidar − predicted.

## What was learned on 2026-11-24 before the runs

- **Under-training.** In every earlier run the training loss at epoch 40 was above the validation
  loss and still falling.
- **Permutation importance** (memory-only model): Sentinel-2 dominates; snowfall is the weather
  input that matters; Sentinel-1 contributes little; degree-days and shortwave are unused.
- **Released model, from its training code** (`notebooks/train_val_test/hyperparameter_tuning/hyperparameter_tuning_final.ipynb`,
  `deep_snow/dataset.py`, `deep_snow/models.py`):
  - eleven inputs: SNODAS depth, blue, SWIR1, NDSI, elevation, northness, slope, curvature, day of
    water year, change in Sentinel-1 cross-ratio, forest cover. **It uses SNODAS.** (An earlier
    statement in this project that it does not was wrong.)
  - ResDepth, 5 levels, 64 filters at the first level, 12.6 M parameters; ours is a 4-level U-Net
    (32–256 filters, 2.0 M) plus 4.6 M in the memory.
  - squared-error loss, counted only where Sentinel-1 and Sentinel-2 are valid; AdamW; learning
    rate and weight decay from a 20-trial random search; rate halved on plateau; best epoch 98 of
    14,540 tiles (about 89,000 updates at batch 16; ours had 15,000 at 40 epochs).
  - flips and 90° rotations; Sentinel-2 scaled over a range reaching about 1.5–1.6 reflectance.
  - validation data folded into training; checkpoint and hyperparameters selected on test loss.
- **Sentinel-2 saturation.** The loader clipped reflectance at 1.0. 4.3% of snow pixels have a
  visible band at the limit, rising to 16.7% where lidar depth exceeds 3 m.
- **MODIS gaps.** 47 of 151 tiles have areas where the MOD10A1 download holds no data on any day
  (2.8% of 500 m pixels; three tiles more than half empty: Poudre 99, Green River 106, Wind River
  128). The cubes were built with the same loader: 22 of 388 cubes have 1 km cells that never
  receive MODIS snow cover (0.7% of cells). Likely cause, not confirmed: tiles that straddle two
  MODIS granules. Not repaired; known limit.
- **Flight timing.** Flights are assigned to fixed 14-day bins from October 1, so a flight can be
  up to a week from the bin centre and from the selected images. This was not the intended design
  (each labelled step centred on its flight) and was not rebuilt for lack of time. Known limit.

## Design choices made

### Normalization scheme "v2" (`temporal_dataset.NORM`, `--norm v2`)

Rules, intended to be simple, uniform and defensible:

1. Convert to physical units only: reflectance (offset removed, floor at 0, no upper limit),
   backscatter in dB, metres, degrees, °C, mm, W/m².
2. Square root for accumulated non-negative amounts: precipitation, snowfall, degree-days, their
   season totals, the PRISM normal, SNODAS depth and SWE. Defined by variable type; all have
   skewness above 1 (1.0–3.2) and below 1.5 after the transform. Reflectance is similarly skewed
   (about 1.1) but is left linear: it mixes two surface types, and a square root would compress
   the bright end.
3. Standardize every continuous input with the mean and standard deviation of the valid pixels of
   2,000 random training crops (`compute_norm_stats.py` → `norm_v2_stats.json`). Global
   statistics, not per tile.
4. Validity masks stay 0/1; window statistics of the masks in the filter bank are not standardized.
5. Missing values are 0 after standardizing (the training mean), with the mask as indicator.
6. Filter-bank outputs are computed from the standardized inputs and standardized the same way.
7. Nothing is clipped. Rare values reach 10–18 standard deviations (33 for one filter-bank output).

The earlier scheme ("v1": fixed ranges and divisors, reflectance clipped at 1) remains the default
and every earlier checkpoint reproduces its logged validation score under it. The target stays
depth / 12 m.

### Augmentation (`--augment`)

Random 90° rotation and left–right flip of every channel, the label and its mask together (eight
orientations), training crops only. Values are not altered: northness and eastness keep the true
compass direction, as in the released model's loader, so direction is read from those channels and
not from the shape of the terrain. The filter bank's eight elevation-gradient outputs are dropped
in augmented runs because their sign would follow the flip.

### Snow disappearance date (`compute_sdd.py`, `--sdd`)

Two static inputs at 500 m, from MOD10A1 water years 2001–2015 (all before the first lidar
flight), stored per tile in `temporal_v0/sdd/` (cubes are not modified):

1. A clear day is snow-covered if NDSI snow cover > 15 (NDSI > 0.15, as in Mirza et al., 2025).
   Cloud, night, no-decision and missing days are gaps; water pixels get no date.
2. A gap counts as snow only if the clear observations on both sides show snow (Gagliano, 2026,
   doi:10.5281/zenodo.21783366).
3. Yearly date = first snow-free day after the longest continuous snow-covered period, as day of
   water year; the last day if the period reaches the end of the year; 0 if there is no snow.
4. Pixel-years with fewer than 30 clear days are dropped; at least 8 years are required.
5. Inputs: the median of the yearly dates and their NMAD.

A multi-year median as a predictor is our own step; the cited sources use yearly dates. Checks:
correct orientation (rank correlation with elevation +0.85 as stored, ≤ +0.16 flipped or
transposed); within a training tile-flight the median date has a median rank correlation of +0.85
with lidar depth at 500 m (elevation +0.80). Median cloud gap before the first snow-free
observation: 1 day. Missing pixels (3.0%) take the training mean.

### Training additions

- Weight averaging (`--ema 0.999`): the averaged model is validated and saved; the un-averaged
  weights are scored every fifth epoch as a check.
- Stop on a non-finite loss.
- Gradient clipping at norm 1.0 was already in every run. Gradient norms have not been logged, so
  the share of clipped updates is unknown.

### Decided against, for now

- A larger or deeper network (298 training cubes; memorization is a concern). Revisited on
  2026-11-25/26: a wider network improved validation and became the starting model; see
  [`model-development-1125-1126.md`](model-development-1125-1126.md).
- Changes to the loss; day of water year as an added feature (both tested before on the released
  model without gains).
- Calibration after training and ensembling of seeds as ways to "improve" the model: the aim is a
  better single model.

## Runs

Queue `scripts/temporal/run_overnight_1124.sh` (log `runs/overnight_1124.log`), 2026-11-24 12:24 to
2026-11-25 05:28. Common to all: `TemporalUNet` with memory, terrain derivatives, filter bank,
season totals, SDD median and NMAD, weight averaging; AdamW, peak learning rate 3e-4, weight decay
1e-4, 5% warm-up then cosine decay to zero; batch 8; 128 px crops; 3,000 crops per epoch; seed 0;
best-validation checkpoint.

| Run | SNODAS | Normalization | Augmentation | Epochs | Flags beyond `--spatial nateng --temporal nateng --sdd --ema 0.999` |
|---|---|---|---|---|---|
| `c1_full_nosnodas` | no | v2 | yes | 120 | `--drop snodas --norm v2 --augment --epochs 120` |
| `c2_full_snodas` | yes | v2 | yes | 120 | `--norm v2 --augment --epochs 120` |
| `c3_fallback_nosnodas` | no | v1 | no | 40 | `--drop snodas` |

Monitoring: `queue_status.sh` (text, and `chats/overnight_status.png`), `queue_stop.sh [skip]`.

## Results

Test tiles: 77 tile-flights shared with the released single model; median and NMAD on snow pixels
(lidar ≥ 0.01 m); residual = predicted − lidar, metres.

| Model | Median | NMAD | RMSE | R² | Median at 4–6 m | Best validation RMSE (epoch) | Station median R² |
|---|---|---|---|---|---|---|---|
| Released single model | +0.004 | 0.346 | 0.491 | 0.907 | −0.18 | — | 0.605 |
| `c2_full_snodas` | −0.037 | 0.329 | 0.447 | 0.923 | −0.27 | 0.344 (87) | 0.716 (not independent) |
| `c1_full_nosnodas` | −0.074 | 0.357 | 0.463 | 0.917 | −0.43 | 0.348 (69) | 0.613 |
| `c3_fallback_nosnodas` | −0.080 | 0.383 | 0.509 | 0.900 | −0.43 | 0.389 (32) | 0.650 |
| Ensemble of c1 and c2 | −0.056 | 0.327 | 0.440 | 0.925 | −0.34 | — | — |

Median residual by lidar depth (0.01–1 / 1–2 / 2–4 / 4–6 m): released +0.07 / 0.00 / −0.09 /
−0.18; c2 +0.05 / −0.05 / −0.16 / −0.27; c1 +0.05 / −0.07 / −0.24 / −0.43.

Validation RMSE through training (epochs 20 / 40 / 60 / 80 / 100 / 120): c1 0.377 / 0.354 / 0.349 /
0.351 / 0.353 / 0.354; c2 0.365 / 0.354 / 0.348 / 0.345 / 0.346 / 0.345.

Five example tile-flights, RMSE (mean bias), all compared pixels:

| Tile-flight | Released | c1 | c2 |
|---|---|---|---|
| Feather, 2023-02-06 | 0.258 (+0.06) | 0.207 (+0.09) | 0.203 (+0.09) |
| Kings, 2019-03-26 | 0.356 (−0.05) | 0.327 (−0.06) | 0.306 (−0.01) |
| Kings, 2019-04-17 | 0.412 (−0.15) | 0.520 (−0.37) | 0.534 (−0.41) |
| Windy Gap, 2022-05-26 | 0.341 (+0.10) | 0.249 (0.00) | 0.236 (+0.01) |
| Kings, 2023-05-28 | 0.408 (+0.07) | 0.382 (−0.19) | 0.337 (−0.10) |

Figures: `chats/candidates_1124/<run>/test_tile_predictions.png` and `snotel_timeseries.png`.

## Findings

1. **The candidate with SNODAS beats the released model on NMAD, RMSE and R²**; the one without
   SNODAS on RMSE and R² but not NMAD.
2. **Both remain biased low**, most in deep snow, where the released model is less biased.
3. **The full candidates are a real gain on validation**: 0.344–0.348 m against 0.360–0.387 m for
   all earlier runs; the seed spread on validation is about 0.010 m.
4. **The gain comes from the new normalization, augmentation and longer training together.** The
   fallback (SDD and weight averaging on the old setup) scores 0.389 m, no better than the
   equivalent earlier runs (0.380–0.382 m). The three components are not separated. c1 was already
   at 0.354 m by epoch 40 of its 120-epoch schedule.
5. **120 epochs is enough.** c1 bottomed at epoch 69 and drifted up slightly; c2 at epoch 87.
6. **SNODAS helps on every lidar measure, but within single-seed noise** (0.004 m on validation;
   0.016 m test RMSE against a seed spread of up to 0.044 m).
7. **Without SNODAS the model is less stable between flights.** At all five Windy Gap stations in
   WY2022, c1 jumps to 1.5–2 times the station depth at one mid-January step and reads 0.2–0.5 m
   low in spring. c2 does not. Cause not yet diagnosed.
8. **Kings, 2019-04-17** is the one example where both candidates lose to the released model
   (about 0.4 m low); possibly the flight-timing limit.

## Caveats

- One seed per run.
- The released model's test scores are optimistic (selected on these tiles, trained with the
  validation data).
- The test tiles have been consulted many times during development. From 2026-11-25, diagnosis
  and tuning use the validation tiles; test is kept for final comparisons.

## Next (agreed 2026-11-25)

An error analysis of the candidates on the validation tiles, extending the released model's
analysis (`notebooks/train_val_test/test/test_best_hyperparameters.ipynb`: random error and bias
against depth, slope, forest cover, aspect, elevation, month, mountain range, snow class, year)
with variables specific to the temporal model (image timing, Sentinel-2 availability, MODIS gaps,
concentration by tile-flight), to choose changes for a tuning round of single-change runs.
Script: `predict_validation_table.py`.

Carried out: results, later runs and decisions are in
[`model-development-1125-1126.md`](model-development-1125-1126.md).
